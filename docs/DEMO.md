# Interactive Demo

[← Project overview](../README.md) · [Quick start](../README.md#-quick-start) · [Deployment](DEPLOYMENT.md)

The screenshots below are actual TripMind interface captures from the project experiment report (December 11, 2026). They illustrate a two-day Shanghai–Hangzhou itinerary and the available UI controls. This captured run used the heuristic fallback because the learned checkpoint was unavailable; it is a functional demonstration, not the learned model's ranking evaluation. See [Experimental Results](RESULTS.md) for the GenUP evaluation.

## Travel request

<div align="center">
  <img src="picture/travel-settings.png" alt="Destination, dates, budget and traveler settings" width="36%" valign="top">
  <img src="picture/travel-preferences.png" alt="Interests, travel pace and preferences" width="36%" valign="top">
</div>

## Itinerary and interactive map

![Itinerary overview, estimated costs and Leaflet map](picture/itinerary-map.png)

The overview combines estimated expenses, attraction counts and the day-filtered map. Dashed connections denote schematic routes rather than road geometry.

## Daily schedule

<div align="center">
  <img src="picture/itinerary-day-1.png" alt="Day one schedule including travel, attractions, meals and lodging" width="47%" valign="top">
  <img src="picture/itinerary-day-2.png" alt="Day two schedule including attractions, meals and return transport" width="47%" valign="top">
</div>

## Interactive POI selection

The exclusion panel lets users select unwanted attractions and request a new plan. No POIs were excluded in these captures.

<details>
<summary>View the complete selection panel</summary>

![POI selection panel, part 1](picture/poi-selection-1.png)

![POI selection panel, part 2](picture/poi-selection-2.png)

</details>

## Attraction images and attribution

![Attraction gallery with source and attribution](picture/attraction-gallery.png)

See [Image Credits](IMAGE_CREDITS.md) for individual photograph licenses and sources.

## Text itinerary

<details>
<summary>View the complete text itinerary, estimated costs and source notes</summary>

![Text itinerary, first part](picture/text-itinerary-1.png)

![Text itinerary, second part and sources](picture/text-itinerary-2.png)

</details>

All figures are original embedded images from the project report, not mockups. Hotel and intercity data are static snapshots; local fares and fallback routes are estimates. No booking or live inventory is implied.
