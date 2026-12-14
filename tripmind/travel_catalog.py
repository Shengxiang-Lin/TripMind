"""Read-only adapters for source-priced hotel, meal and intercity records."""
from __future__ import annotations
from functools import lru_cache
import json, math, sqlite3
from pathlib import Path
from .models import POI
from .processing.common import CITY_NAMES, canonical_city
from tripmind.time_utils import parse_clock_minutes

SOURCE = 'ChinaTravel-Sandbox static snapshot; not a booking/availability quote'

def city_of(value):
    value = str(value).strip()
    canonical = canonical_city(value)
    if canonical in CITY_NAMES:
        return canonical
    matches = [c for c in CITY_NAMES if value.startswith(c)]
    return max(matches, key=len) if matches else None

def number(value, positive=False):
    result = float(value)
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError('Invalid source price/duration')
    return result

def venue(record, key, category):
    lat, lon = float(record['lat']), float(record['lon'])
    if not math.isfinite(lat + lon) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError('Invalid venue coordinates')
    opening, closing = record.get('opentime', '00:00'), record.get('endtime', '24:00')
    if parse_clock_minutes(closing) <= parse_clock_minutes(opening):
        closing = '24:00'
    return POI(poi_id=key, city=city_of(record['city']), name=record['name'], category=category,
        latitude=lat, longitude=lon, ticket_price=number(record.get('price',0)),
        recommended_duration=60 if category=='restaurant' else 20,
        opening_time=opening, closing_time=closing, popularity=.5, tags=[], suitable_groups=[],
        source=SOURCE, source_metadata={'record_key':key, 'source_payload':record})

class TravelCatalog:
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise ValueError('完整规划需要处理后的 catalog.sqlite，请先执行 python -m scripts.build_data。')
        self.hotels, self.restaurants, self.transports, self.locations = [], [], [], {}
        self.rejected = 0
        with sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro', uri=True) as db:
            for table in ['restaurants','accommodations','poi','trains','flights']:
                for key, payload in db.execute(f'SELECT record_key,payload FROM {table} WHERE language=?',('zh',)):
                    row=json.loads(payload)
                    try:
                        if table in {'restaurants','accommodations'}:
                            v=venue(row,key,'restaurant' if table=='restaurants' else 'hotel')
                            if v.ticket_price <= 0:continue
                            (self.restaurants if table=='restaurants' else self.hotels).append(v)
                        elif table=='poi':
                            v=venue(row,key,'terminal');self.locations.setdefault(v.name,v)
                        else:
                            trip=self._transport(row,key,table)
                            if trip:self.transports.append(trip)
                    except (ValueError,KeyError,TypeError):
                        self.rejected += 1
        self.transports.sort(key=lambda x:(x['cost_per_person'],x['duration_min'],x['record_key']))

    def _transport(self,row,key,table):
        origin=city_of(row.get('route_origin_city',row['From']))
        destination=city_of(row.get('route_destination_city',row['To']))
        if not origin or not destination or origin==destination:return None
        start,end=parse_clock_minutes(row['BeginTime']),parse_clock_minutes(row['EndTime'])
        duration=round(number(row['Duration'],True)*60)
        while end<start:end+=1440
        if end==start and duration>0:end+=1440
        if abs(end-start-duration)>10:return None
        price=number(row['Cost'],True)
        return dict(record_key=key,origin_city=origin,destination_city=destination,
            origin=row['From'],destination=row['To'],departure_min=start,arrival_min=end,
            duration_min=end-start,cost_per_person=price,mode='train' if table=='trains' else 'flight',
            service_id=str(row.get('TrainID',row.get('FlightID',''))),source=SOURCE)

    def options(self,origin,destination,mode):
        return [t for t in self.transports if t['origin_city']==origin and t['destination_city']==destination
                and (mode=='auto' or t['mode']==mode)]

    def terminal(self,name,city,center):
        if name in self.locations:return self.locations[name]
        return POI('terminal:'+name,city,name,'terminal',center[1],center[0],0,0,'00:00','24:00',.5,[],[],
            source_metadata={'approximate_terminal':True})

@lru_cache(maxsize=4)
def load_travel_catalog(path):
    return TravelCatalog(path)
