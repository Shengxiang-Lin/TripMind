() => {
  // Leaflet 1.9.4 is loaded in the page head. All itinerary data is escaped
  // JSON, never executable script. Native Gradio callbacks remain unchanged.
  if (window.__tripmindMapBooted) return;
  window.__tripmindMapBooted = true;
  const active = new Map();
  const watched = new WeakSet();
  let scheduled = false;
  const colors = new Set(["#0e8279", "#6b54bc", "#cf703b", "#2877b5", "#bd4d78"]);
  const text = (element, value) => {
    if (element && element.textContent !== value) element.textContent = value;
  };
  const roots = () => [document, ...Array.from(document.querySelectorAll("gradio-app"))
    .map(x => x.shadowRoot).filter(Boolean)];
  function showMap(widget) {
    const raw = widget.dataset.tmMap;
    const canvas = widget.querySelector(".tm-map-canvas");
    const status = widget.querySelector(".tm-map-status");
    if (!raw || !canvas || !status) return;
    const old = active.get(widget);
    if (old && old.raw === raw && old.canvas === canvas) return;
    if (old) { old.resize?.disconnect(); old.map.remove(); active.delete(widget); }
    if (!window.L) {
      text(status, "地图组件正在加载；若持续不可用，请检查浏览器网络或 CDN。");
      return;
    }
    let payload;
    try { payload = JSON.parse(raw); } catch (_) { text(status, "地图数据暂不可用。"); return; }
    const L = window.L;
    const days = payload.days || [];
    if (!days.some(d => d.markers.length || d.segments.length)) {
      text(status, "当前行程暂无可定位地点。"); return;
    }
    const map = L.map(canvas, {scrollWheelZoom: false, zoomControl: true, preferCanvas: true});
    const groups = new Map();
    let tileError = false;
    const tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(map);
    const summarize = () => (payload.has_road_geometry ? "实线为道路几何；" : "") +
      (payload.has_schematic ? "虚线仅为示意连线；" : "") + "数字为当日景点顺序。";
    tiles.on("tileerror", () => {
      tileError = true; text(status, "地图底图暂不可用；标记及连线仍可查看。" + summarize());
    });
    const fit = selection => {
      const visible = selection === "all" ? [...groups.values()] : [groups.get(selection)].filter(Boolean);
      const points = visible.flatMap(g => g.bounds);
      if (points.length === 1) map.setView(points[0], 14);
      else if (points.length) map.fitBounds(points, {padding: [28, 28], maxZoom: 15});
    };
    for (const d of days) {
      const color = colors.has(d.color) ? d.color : "#0e8279";
      const layer = L.layerGroup();
      const bounds = [];
      for (const s of d.segments) {
        const poly = L.polyline(s.points, {
          color, weight: s.road_geometry ? 4 : 3, opacity: .8,
          dashArray: s.road_geometry ? undefined : "6 7"
        }).addTo(layer);
        const info = document.createElement("span");
        info.textContent = s.origin + " → " + s.destination + " · " + s.distance_km +
          " km / " + s.duration_min + " 分钟（" +
          (s.matrix_grounded ? "规划路网距离" : "规划估算距离") + "）";
        poly.bindTooltip(info);
        bounds.push(...s.points);
      }
      for (const m of d.markers) {
        const iconEl = document.createElement("span");
        iconEl.className = "tm-map-pin";
        iconEl.style.backgroundColor = color;
        iconEl.textContent = m.symbol;
        const icon = L.divIcon({className: "tm-leaflet-marker", html: iconEl,
          iconSize: [30, 30], iconAnchor: [15, 15]});
        const marker = L.marker(m.coords, {icon, title: m.name, keyboard: true}).addTo(layer);
        const popup = document.createElement("div");
        popup.className = "tm-map-popup";
        const heading = document.createElement("strong"); heading.textContent = m.name;
        const details = document.createElement("p");
        details.textContent = "第 " + d.day + " 天 · " + m.time +
          (m.cost != null ? " · " + payload.currency + " " + Number(m.cost).toFixed(2) : "") +
          (m.score != null ? " · 偏好 " + Number(m.score).toFixed(2) : "");
        const jump = document.createElement("button");
        jump.type = "button"; jump.textContent = "查看行程";
        jump.onclick = () => {
          const wrap = widget.closest(".tm-plan-workspace");
          const target = Array.from(wrap?.querySelectorAll("[data-tm-map-key]") || [])
            .find(x => x.dataset.tmMapKey === m.key);
          if (target) {
            target.scrollIntoView({block: "center", behavior: "smooth"});
            target.classList.add("tm-highlight");
            setTimeout(() => target.classList.remove("tm-highlight"), 1800);
          }
        };
        popup.append(heading, details, jump);
        marker.bindPopup(popup);
        bounds.push(m.coords);
      }
      layer.addTo(map); groups.set(String(d.day), {layer, bounds});
    }
    const select = (selection) => {
      groups.forEach((g, key) => {
        const show = selection === "all" || key === selection;
        if (show && !map.hasLayer(g.layer)) g.layer.addTo(map);
        if (!show && map.hasLayer(g.layer)) map.removeLayer(g.layer);
      });
      widget.querySelectorAll("[data-map-day]").forEach(btn => {
        btn.setAttribute("aria-pressed", String(btn.dataset.mapDay === selection));
      });
      fit(selection);
    };
    widget.querySelectorAll("[data-map-day]").forEach(btn => {
      btn.onclick = () => select(btn.dataset.mapDay);
    });
    fit("all");
    if (!tileError) text(status, summarize());
    const resize = typeof ResizeObserver === "function" ? new ResizeObserver(() => map.invalidateSize({pan:false})) : null;
    resize?.observe(canvas);
    active.set(widget, {raw, map, canvas, resize});
    requestAnimationFrame(() => map.invalidateSize());
  }
  function scan() {
    scheduled = false;
    for (const [widget, state] of active) {
      if (!widget.isConnected) {
        state.resize?.disconnect(); state.map.remove(); active.delete(widget);
      }
    }
    for (const root of roots()) {
      if (!watched.has(root)) {
        watched.add(root);
        observer.observe(root, {childList:true, subtree:true, attributes:true, attributeFilter:["data-tm-map"]});
      }
      root.querySelectorAll(".tm-map-widget").forEach(widget => {
        try { showMap(widget); }
        catch (_) { text(widget.querySelector(".tm-map-status"), "地图暂不可用，行程仍可阅读。"); }
      });
    }
  }
  function queue() {
    if (!scheduled) { scheduled = true; requestAnimationFrame(scan); }
  }
  const observer = new MutationObserver(queue);
  scan();
  // Covers a slow CDN load and late-mounted Gradio shadow roots.
  let attempts = 0;
  const boot = setInterval(() => { queue(); if (window.L || ++attempts >= 40) clearInterval(boot); }, 500);
}
