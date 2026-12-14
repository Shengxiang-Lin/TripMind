# Deployment

[← Project overview](../README.md) · [Installation](INSTALLATION.md)

From the repository root:

```bash
.venv/bin/python -m scripts.run --device cpu --port 7861
# Or select an available GPU with --device cuda:0.
```

## Background operation

```bash
.venv/bin/python -m scripts.run --background --device cpu --port 7861
.venv/bin/python -m scripts.run --status
tail -f logs/app.log
.venv/bin/python -m scripts.run --stop
```

The managed app binds to loopback. For a remote installation, establish an SSH tunnel from a separate local terminal (replace user and host):

```bash
ssh -N -o ExitOnForwardFailure=yes -L 17861:127.0.0.1:7861 user@server
```

Open http://127.0.0.1:17861. Local and remote ports need not match. Stop foreground apps with Ctrl+C; the managed stop command applies to processes recorded in `run/app.json`.

## Map

Leaflet and OpenStreetMap require no additional API key, but the browser must reach their CDN and tile server. The default dashed lines indicate schematic links, not road geometry. Enable optional directions using the existing ORS key:

```bash
TRIPMIND_MAP_DIRECTIONS=1 .venv/bin/python -m scripts.run --device cpu --port 7861
```

At most 12 additional directions requests are attempted per itinerary. Solid lines indicate available road geometry. The map does not change planning distances, durations, or costs. Approximate or missing coordinates are omitted. Follow the [OSM tile policy](https://operations.osmfoundation.org/policies/tiles/).

### Activate an evaluated checkpoint

A candidate must pass the paired comparison against the currently active model: NDCG@5 improvement of at least 0.005 and a positive lower 95% confidence bound. The activation command verifies evidence identity, checks model loading, retains the previous checkpoint outside the project, and can restart the managed application:

```bash
.venv/bin/python -m scripts.activate \
  --checkpoint models/runs/preference-new/best \
  --evidence reports/evaluations/preference-new/test.json \
  --restart --device cpu --port 7861
```

Activation compares against an existing active checkpoint. To try a new model without replacing it, set `TRIPMIND_PREFERENCE_CHECKPOINT` to its `best/` directory and use `TRIPMIND_PREFERENCE_PROVIDER=learned`. Restart the service when replacing a checkpoint.
