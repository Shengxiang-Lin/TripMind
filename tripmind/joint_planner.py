"""Budgeted single-destination trip with meals, lodging and optional round trip.

All purchased services use source snapshot prices. Local fares and missing terminal
coordinates are explicitly labelled estimates. No booking or live inventory is implied.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, timedelta
import math
from .geo import city_center, haversine_km, reach_km
from .map_provider import LocalMapProvider
from .models import DayPlan, ScheduleItem, RouteLeg
from .text import is_blocked_place
from .time_utils import parse_clock_minutes
from .travel_catalog import SOURCE

MEALS = [('breakfast',480,600,30),('lunch',690,840,60),('dinner',1050,1230,60)]

@dataclass
class JointResult:
    days: list
    costs: dict
    hotel: dict
    intercity: list
    warnings: list

class UnifiedTripPlanner:
    def __init__(self, map_provider, catalog):
        self.map, self.catalog = map_provider, catalog

    def plan(self, profile, ranked, blocked_pois=None):
        """Try bounded catalog combinations and return the first feasible trip."""
        self._validate_profile(profile)
        center = city_center(profile.city, [x.poi for x in ranked])
        chosen = self._select_attractions(profile, ranked, blocked_pois, center)
        food = self._select_restaurants(profile, center)
        hotels, inbound, outbound = self._select_trip_options(profile, center)

        errors = []
        for _, hotel, incoming, outgoing in self._rank_combinations(
            profile, hotels, inbound, outbound
        ):
            try:
                return self._attempt(profile, chosen, food, hotel, incoming, outgoing, center)
            except ValueError as exc:
                errors.append(str(exc))
        reason = errors[0] if errors else "交通和住宿已超过总预算"
        raise ValueError(
            "在当前候选、预算和时间范围内未找到完整可行行程："
            + reason
            + "。请增加预算、减少人数或调整交通方式。"
        )

    @staticmethod
    def _validate_profile(profile):
        for key in ("party_size", "rooms"):
            value = getattr(profile, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("人数和房间数必须为正整数。")
        if profile.currency != "CNY":
            raise ValueError("当前完整规划的数据价格为 CNY，请使用人民币预算。")
        if profile.intercity_mode not in {"auto", "train", "flight"}:
            raise ValueError("跨城方式必须为 auto/train/flight。")

    def _select_attractions(self, profile, ranked, blocked_pois, center):
        candidates = [
            x for x in ranked if not is_blocked_place(x.poi.name, blocked_pois or set())
        ]
        nearby = [
            x for x in candidates
            if self.distance(x.poi, center) <= max(12, reach_km(profile.transport_preference))
        ]
        if nearby:
            candidates = nearby

        # Maintain category alternatives without unbounded routing matrices.
        chosen = candidates[:18]
        seen = {x.poi.poi_id for x in chosen}
        for x in candidates:
            if x.poi.poi_id not in seen and x.poi.category not in {
                a.poi.category for a in chosen
            }:
                chosen.append(x)
                seen.add(x.poi.poi_id)
            if len(chosen) >= 24:
                break
        return chosen

    def _select_restaurants(self, profile, center):
        food = [
            x for x in self.catalog.restaurants
            if x.city == profile.city and self.distance(x, center) <= 15
        ]
        if not food:
            raise ValueError("目的地没有可用的带价格餐厅，无法核算完整预算。")

        selected = {}
        for _, start, end, duration in MEALS:
            available = [
                x for x in food
                if parse_clock_minutes(x.opening_time) + duration <= end
                and parse_clock_minutes(x.closing_time) >= start + duration
            ]
            target = min(100, profile.budget * .25 / (profile.party_size * max(1, profile.days) * 3))
            pools = [
                sorted(available, key=lambda x: x.ticket_price + self.distance(x, center) * 4)[:2],
                sorted(available, key=lambda x: abs(x.ticket_price - target) + self.distance(x, center) * 2)[:3],
            ]
            for pool in pools:
                for x in pool:
                    selected[x.poi_id] = x
        return list(selected.values())

    def _select_trip_options(self, profile, center):
        nights = max(0, profile.days - 1)
        hotels = [None]
        if nights:
            hotels = sorted(
                [x for x in self.catalog.hotels
                 if x.city == profile.city and self.distance(x, center) <= 12],
                key=lambda x: x.ticket_price * profile.rooms * nights + self.distance(x, center) * 20,
            )[:6]
            if not hotels:
                raise ValueError("目的地没有可用的带价格酒店，无法安排住宿。")

        inbound, outbound = [None], [None]
        if profile.origin_city and profile.origin_city != profile.city:
            inbound = [
                t for t in self.catalog.options(profile.origin_city, profile.city, profile.intercity_mode)
                if t["arrival_min"] <= 17 * 60 and t["departure_min"] >= 5 * 60
            ]
            inbound = sorted(
                inbound,
                key=lambda t: t["cost_per_person"] * profile.party_size + max(0, t["arrival_min"] - 600) * .7,
            )[:6]
            if profile.return_trip:
                outbound = [
                    t for t in self.catalog.options(profile.city, profile.origin_city, profile.intercity_mode)
                    if 17 * 60 <= t["departure_min"] <= 23 * 60
                ]
                outbound = sorted(
                    outbound,
                    key=lambda t: t["cost_per_person"] * profile.party_size + max(0, 1200 - t["departure_min"]) * .5,
                )[:6]
            if not inbound or not outbound:
                raise ValueError("静态交通表中没有满足首末日时间要求的直达班次，请调整城市或交通方式。")
        return hotels, inbound, outbound

    @staticmethod
    def _rank_combinations(profile, hotels, inbound, outbound):
        """Preserve the existing cost/time priority and bounded search."""
        nights = max(0, profile.days - 1)
        combinations = []
        for hotel in hotels:
            for incoming in inbound:
                for outgoing in outbound:
                    fixed = (
                        (hotel.ticket_price * profile.rooms * nights if hotel else 0)
                        + sum(t["cost_per_person"] * profile.party_size for t in [incoming, outgoing] if t)
                    )
                    penalty = (
                        (max(0, incoming["arrival_min"] - 600) * .7 if incoming else 0)
                        + (max(0, 1200 - outgoing["departure_min"]) * .5 if outgoing else 0)
                    )
                    if fixed < profile.budget:
                        combinations.append((fixed + penalty, hotel, incoming, outgoing))
        return sorted(combinations, key=lambda x: x[0])[:18]

    @staticmethod
    def distance(p,center):return haversine_km(p.latitude,p.longitude,*center)

    @staticmethod
    def fare(leg,profile):
        if not leg or leg.distance_km==0:return 0.0
        if leg.mode in {'walking','cycling'}:return 0.0
        if leg.mode=='transit':return 4.0*profile.party_size
        return round(max(12,leg.distance_km*2.5)*math.ceil(profile.party_size/4),2)

    def _attempt(self,p,ranked,food,hotel,incoming,outgoing,center):
        nights=max(0,p.days-1)
        costs={'tickets':0.0,'meals':0.0,'accommodation':round(hotel.ticket_price*p.rooms*nights,2) if hotel else 0.0,
            'intercity':round(sum(t['cost_per_person']*p.party_size for t in [incoming,outgoing] if t),2),'local_transport':0.0}
        inbound_terminal=self.catalog.terminal(incoming['destination'],p.city,center) if incoming else None
        outbound_terminal=self.catalog.terminal(outgoing['origin'],p.city,center) if outgoing else None
        presence=[]
        for day in range(1,p.days+1):
            start=max(480,incoming['arrival_min']+(45 if incoming['mode']=='flight' else 20)) if incoming and day==1 else 480
            end=outgoing['departure_min']-(120 if outgoing['mode']=='flight' else 45) if outgoing and day==p.days else 1290
            if end-start<180:raise ValueError('首末日交通挤占了游玩和用餐时间')
            slots=[m for m in MEALS if start<=m[2]-m[3] and end>=m[1]+m[3]]
            presence.append((start,end,slots))
        remaining_meals=sum(len(x[2]) for x in presence)
        meal_floor=min(x.ticket_price for x in food)*p.party_size
        if sum(costs.values())+remaining_meals*meal_floor>p.budget:raise ValueError('住宿、交通和最低餐饮开销超过总预算')
        venues={v.poi_id:v for v in [*[x.poi for x in ranked],*food,hotel,inbound_terminal,outbound_terminal] if v}
        points=list(venues.values());indices={v.poi_id:i for i,v in enumerate(points)}
        matrix=self.map.matrix(points,p.transport_preference) if len(points)>1 else None
        transfer_matrix = None
        if (incoming or outgoing) and p.transport_preference in {'walking','cycling'}:
            transfer_matrix = self.map.matrix(points,'driving')
        estimated=False
        def leg(a,b):
            nonlocal estimated
            if a is None or a.poi_id==b.poi_id:return None
            if a.source_metadata.get('approximate_terminal') or b.source_metadata.get('approximate_terminal'):
                result=LocalMapProvider().route(a,b,'driving')
                result=replace(result,duration_min=max(45,result.duration_min),source='terminal_transfer_estimate')
            else:
                i,j=indices[a.poi_id],indices[b.poi_id]
                selected_matrix=transfer_matrix if transfer_matrix is not None and 'terminal' in {a.category,b.category} else matrix
                mode='driving' if selected_matrix is transfer_matrix and transfer_matrix is not None else p.transport_preference
                duration,distance=selected_matrix.durations_min[i][j],selected_matrix.distances_km[i][j]
                if duration is None or distance is None:raise ValueError('所选地点之间没有可达路线')
                result=RouteLeg(a.name,b.name,distance,duration,mode,selected_matrix.source,selected_matrix.grounded)
            if not result.grounded:estimated=True
            return result
        def total():return sum(costs.values())
        from .map_view import venue_location
        days=[];remaining=list(ranked);all_intercity=[];used_restaurants=Counter()
        for day_index,(start,hard_end,slots) in enumerate(presence,1):
            current=start;previous=hotel if hotel and day_index>1 else inbound_terminal if day_index==1 else None
            end_anchor=outbound_terminal if day_index==p.days and outgoing else hotel
            events=[];items=[];category_counts=Counter();distance=0.;travel_time=0
            initial_total=total();night_cost=hotel.ticket_price*p.rooms if hotel and day_index<p.days else 0
            def append_event(kind,name,begin,end,cost=0,route=None,source=SOURCE,venue=None,**extra):
                nonlocal distance,travel_time
                if route:distance+=route.distance_km;travel_time+=route.duration_min
                e=dict(kind=kind,name=name,start_min=begin,end_min=end,cost=round(cost,2),
                    travel_from_previous=vars(route) if route else None,local_transport_cost=self.fare(route,p),source=source,
                    location=venue_location(venue),route_origin=venue_location(previous) if route else None,**extra)
                events.append(e);return e
            if incoming and day_index==1:
                t=dict(incoming,day=1,cost=round(incoming['cost_per_person']*p.party_size,2),direction='outbound')
                all_intercity.append(t)
                boarding=120 if incoming['mode']=='flight' else 45
                append_event('boarding_buffer','出发站候车/值机安检',max(0,t['departure_min']-boarding),t['departure_min'],source='planning_buffer')
                append_event('intercity',t['service_id']+' '+t['origin']+' → '+t['destination'],t['departure_min'],t['arrival_min'],t['cost'],details=t)
                append_event('arrival_buffer','到站/落地接驳准备',t['arrival_min'],start,source='planning_buffer',venue=inbound_terminal)
            if hotel and day_index==p.days and day_index>1:
                append_event('checkout','退房：'+hotel.name,current,current+15,source='assumed_checkout_before_12:00',venue=hotel);current+=15
            def fits_return(location,end):
                if end_anchor is None:return end<=hard_end,0
                try:return_leg=leg(location,end_anchor)
                except ValueError:return False,0
                duration=return_leg.duration_min if return_leg else 0
                return end+duration+(20 if hotel and end_anchor.poi_id==hotel.poi_id and day_index<p.days else 0)<=hard_end,self.fare(return_leg,p)
            def attractions(until):
                nonlocal current,previous
                cap={'relaxed':3,'normal':4,'intensive':5}.get(p.pace,4)
                while len(items)<cap:
                    feasible=[]
                    for candidate in remaining:
                        v=candidate.poi
                        if category_counts[v.category]>=2:continue
                        try:r=leg(previous,v)
                        except ValueError:continue
                        arrival=current+(r.duration_min if r else 0)
                        begin=max(arrival,parse_clock_minutes(v.opening_time));end=begin+v.recommended_duration
                        ticket=v.ticket_price*p.party_size;local=self.fare(r,p)
                        fits,reserve=fits_return(v,end+15)
                        if end>min(until,parse_clock_minutes(v.closing_time)) or not fits:continue
                        if total()+ticket+local+remaining_meals*meal_floor+reserve>p.budget:continue
                        utility=candidate.score-min(.3,(r.distance_km if r else 0)/30)
                        feasible.append((utility,candidate,r,begin,end,ticket,local))
                    if not feasible:break
                    feasible.sort(key=lambda x:x[0],reverse=True);choice=feasible[0]
                    if len(category_counts)==1:choice=next((x for x in feasible if x[1].poi.category not in category_counts),choice)
                    _,candidate,r,begin,end,ticket,local=choice;v=candidate.poi
                    items.append(ScheduleItem(v,begin,end,candidate.score,r,candidate.reasons))
                    append_event('attraction',v.name,begin,end,ticket,r,venue=v,poi_id=v.poi_id,unit_price=v.ticket_price,quantity=p.party_size,score=candidate.score)
                    costs['tickets']+=ticket;costs['local_transport']+=local
                    current=end+15;previous=v;category_counts[v.category]+=1;remaining.remove(candidate)
            for meal,window_start,window_end,duration in slots:
                attractions(min(window_start-30,hard_end-60))
                options=[]
                for v in food:
                    try:r=leg(previous,v)
                    except ValueError:continue
                    begin=max(current+(r.duration_min if r else 0),window_start,parse_clock_minutes(v.opening_time))
                    end=begin+duration;local=self.fare(r,p);price=v.ticket_price*p.party_size
                    fits,reserve=fits_return(v,end+10)
                    if end>min(window_end,parse_clock_minutes(v.closing_time)) or not fits:continue
                    if total()+price+local+(remaining_meals-1)*meal_floor+reserve>p.budget:continue
                    target=min(100,p.budget*.25/(p.party_size*max(1,p.days)*3))
                    utility=abs(v.ticket_price-target)*.5+(r.duration_min if r else 0)*.6+used_restaurants[v.poi_id]*12
                    options.append((utility,v,r,begin,end,price,local))
                if not options:raise ValueError('没有同时满足营业时间、接驳和预算的'+{'breakfast':'早餐','lunch':'午餐','dinner':'晚餐'}[meal])
                _,v,r,begin,end,price,local=min(options,key=lambda x:x[0])
                append_event('meal',v.name,begin,end,price,r,venue=v,meal=meal,unit_price=v.ticket_price,quantity=p.party_size,
                    cuisine=v.source_metadata['source_payload'].get('cuisine',''),recommended_food=v.source_metadata['source_payload'].get('recommendedfood',''))
                costs['meals']+=price;costs['local_transport']+=local;remaining_meals-=1;used_restaurants[v.poi_id]+=1
                current=end+10;previous=v
            attractions(hard_end-45 if end_anchor else hard_end)
            if end_anchor:
                r=leg(previous,end_anchor);arrival=current+(r.duration_min if r else 0)
                local=self.fare(r,p)
                if arrival+(20 if hotel and day_index<p.days else 0)>hard_end or total()+local>p.budget:raise ValueError('酒店或车站接驳超出时间/预算')
                costs['local_transport']+=local
                if day_index==p.days and outgoing:
                    append_event('terminal_transfer','前往 '+end_anchor.name,current,arrival,0,r,source='routing',venue=end_anchor)
                    append_event('boarding_buffer','候车/值机安检',arrival,outgoing['departure_min'],source='planning_buffer')
                    t=dict(outgoing,day=day_index,cost=round(outgoing['cost_per_person']*p.party_size,2),direction='return')
                    all_intercity.append(t)
                    append_event('intercity',t['service_id']+' '+t['origin']+' → '+t['destination'],t['departure_min'],t['arrival_min'],t['cost'],details=t)
                elif day_index<p.days:
                    append_event('hotel_checkin' if day_index==1 else 'hotel_return',hotel.name,arrival,arrival+20,night_cost,r,venue=hotel,
                        unit_price=hotel.ticket_price,quantity=p.rooms,source=SOURCE)
            if not items:raise ValueError('当日食宿交通占用了全部可游玩时间')
            event_cost=sum(e['cost'] for e in events)
            # Local fares are budget estimates; other prices come from the snapshot.
            local_day=round(total()-initial_total-sum(e['cost'] for e in events if e['kind'] in {'attraction','meal'}),2)
            days.append(DayPlan(day_index,items,round(event_cost+local_day,2),round(distance,2),travel_time,events))
        costs={k:round(v,2) for k,v in costs.items()}
        hotel_info={}
        if hotel:
            hotel_info=dict(name=hotel.name,record_key=hotel.poi_id,price_per_room_night=hotel.ticket_price,rooms=p.rooms,nights=nights,
                total_cost=costs['accommodation'],latitude=hotel.latitude,longitude=hotel.longitude,source=SOURCE,
                occupancy_note='房间数由用户指定；不推断床型/入住人数限制，需自行确认',checkin_assumption='14:00后',checkout_assumption='12:00前')
            if p.start_date:
                start_date=date.fromisoformat(p.start_date)
                hotel_info.update(checkin_date=start_date.isoformat(),checkout_date=(start_date+timedelta(days=nights)).isoformat())
        for t in all_intercity:
            t['arrival_day']=t['day']+t['arrival_min']//1440
            if p.start_date:
                start_date=date.fromisoformat(p.start_date)
                t['departure_date']=(start_date+timedelta(days=t['day']-1)).isoformat()
                t['arrival_date']=(start_date+timedelta(days=t['arrival_day']-1)).isoformat()
        warnings=['步行/骑行游玩时，车站/机场的长距离接驳按驾车安排并单独计费。','酒店、餐厅、班次及票价来自静态快照，未查询实时余房/余票，未执行预订。',
            '景点门票为0可能表示免费或源数据未提供，请以官方价格为准。','总预算按全部出行人数计算；餐饮按人次、门票和城际票按人数、住宿按房间数×晚数计费。',
            '餐饮仅安排在目的地停留时段内的餐次；途中餐饮和个人杂费未包含。','市内交通费用为估算：步行/自备骑行0元，公交4元/人/段，驾车按每4人一辆、每段max(12元,2.5元/km)；不含出发城市的接驳。',
            '铁路预留45分钟、航班120分钟候车/值机；酒店入住14:00后、退房12:00前为规划假设。']
        if estimated:warnings.append('部分市内路线或缺少坐标的车站/机场接驳使用估算，缺少坐标时至少预留45分钟。')
        if p.origin_city==p.city or not p.origin_city:warnings.append('未指定异地出发城市，本次仅安排目的地内食宿游。')
        return JointResult(days,costs,hotel_info,all_intercity,warnings)
