# Retail Video Analytics

[![CI](https://github.com/digvijay-data/retail-video-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/digvijay-data/retail-video-analytics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![No GPU](https://img.shields.io/badge/GPU-not%20needed-0b7a5e)
![Licence](https://img.shields.io/badge/licence-MIT-lightgrey)

**Turns the cameras a shop already has into footfall, queue and empty-shelf numbers. It runs on an
ordinary computer in the shop, and it never identifies anyone.**

![Demo](docs/images/demo.gif)

## The business problem

A shop knows what it sold. It does not know how many people came in and left without buying, how long
the queue was at 5 pm, or how long a shelf stood empty. The cameras saw all of it, but nobody has time
to watch the recordings. Ready-made people counters need their own hardware at every door.

| Question | Where the answer is |
|---|---|
| How many people came in, hour by hour? | Door line, in and out |
| When do we need a second person at the till? | Queue length: average, longest, and an alert |
| Were customers waiting while nobody was serving? | Queue area combined with a staff area |
| Which shelf needs filling? | Shelf photo cut into cells, with an alert |

## Results

Tested on real CCTV of a cafe counter and its entrance ([MEVA](https://mevadata.org) dataset), with
people crossing in groups, standing in the doorway and hiding each other. I counted by hand first and
ran the system afterwards.

| Test | Result |
|---|---|
| **Door**, 40 minutes on two days, 40 real crossings | **32 found, 4 false.** Total counted: 36 |
| Same footage with a plain "box crosses line" counter | 35 found, **82 false**. Total counted: 117 |
| **Queue length**, 69 moments on two days | Exact in 74%, at most one person off in 99% |
| **Is somebody serving?** 66 moments | Right in 91% |
| **Empty shelf**, 242 shelf areas in 141 shop photos | 94% of empty ones found, 1.3% of stocked ones wrongly flagged |
| **Speed**, no graphics card | 92 ms per picture on one core of a 2.1 GHz server processor |

`shopfloor evaluate` repeats the door and queue tests from the stored boxes in about half a minute.

**How the door test came about.** My first version scored badly on its first unseen footage: 20 of 31
crossings found and 15 false ones. A man leaning next to the door was counted each time someone
walked in front of his legs. I fixed that, moved the footage to the development set, and counted 40
fresh minutes for the table above. All the counts are in [eval/door_labels.json](eval/door_labels.json).

### What it cannot do yet

- One building was tested, not a supermarket. A new door needs its own check, see
  [deployment](docs/DEPLOYMENT.md).
- 8 of 40 crossings were missed, mostly in groups or when someone, or a loaded trolley, hides the
  person.
- Staff who use the door are counted as visitors. The same person coming back counts twice.
- Shelf areas were picked by hand and clear-cut, so real shelves will be harder. The photos were
  tested in five rounds, always on photos the model had not seen.
- How long each person stays is measured but its accuracy was not tested. A person who is hidden for
  a while starts a new stay.
- A camera that goes dark raises an alert. A camera that keeps sending the same frozen picture does not.
- Live streaming was tested with a simulated RTSP camera, including a lost connection. No physical
  camera was tested.

## Privacy

- There is no face recognition, no re-identification and no model that could tell two people apart.
- Video is never saved. The database holds counts, times and alerts.
- The live view replaces people with blocks. Someone the detector misses would stay visible, so give
  access only to people who may see the camera anyway.

![Live view with people turned into blocks](docs/images/preview.jpg)

## How it works

![Architecture](docs/images/architecture.png)

Counting at a door sounds like "did the box cross the line". On real footage that fails, because
the lower edge of a box jumps whenever somebody's legs are hidden. Four checks deal with it:

1. **Height.** The system learns how tall people look at each distance. A box that is too short has
   hidden feet, so the position is worked out from the head.
2. **Patience.** A crossing counts only if the person is still across two seconds later.
3. **Movement.** Somebody whose head stayed in place has not walked through a door.
4. **The sill.** Doorways are bright and people vanish into them. Whoever is last seen on the sill,
   coming from inside, has left.

## Screenshots

| The day | Shop floor |
|---|---|
| ![Day](docs/images/day.png) | ![Floor](docs/images/floor.jpg) |

![Shelf check](docs/images/shelf.jpg)

## Quick start

```bash
git clone https://github.com/digvijay-data/retail-video-analytics
cd retail-video-analytics
pip install -e .
shopfloor demo          # http://localhost:8000
```

The demo needs no camera. It replays 100 minutes of the test footage as stored boxes, through the same
code that handles a live camera, and the shelf check works with your own photos.

With Docker: `docker build -t shopfloor . && docker run -p 8000:8000 shopfloor`

**Your own video**

```bash
cp configs/example.yaml configs/shop.yaml       # set the source to a file or an RTSP address
shopfloor calibrate my_video.mp4                # learns how tall people look
shopfloor run configs/shop.yaml                 # for files
shopfloor serve configs/shop.yaml               # for live cameras, with dashboard
```

Door lines and areas are drawn with the mouse on the **Set up** page. A new shop is one text file, no
new code. Running it for real is described in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

39 tests cover the counting rules, alerts, a dead camera, storage, the API and a video file from start to finish. One of
them repeats the published accuracy and fails if it changes.

## Built with

Python, D-FINE (ONNX Runtime), OpenCV, NumPy and SciPy, FastAPI, SQLite, plain JavaScript, Docker,
GitHub Actions. The shelf model was trained with timm and scikit-learn.

| Folder | What is in it |
|---|---|
| `shopfloor/` | Detector, tracker, counting rules, API and dashboard |
| `configs/` | One file per shop |
| `eval/` | Hand counts and stored boxes for the accuracy test |
| `scripts/` | Model export, shelf training, demo data |

## Licence

The code is MIT. Models and footage come from others under Apache-2.0 and Creative Commons licences
that allow commercial use: see [THIRD_PARTY.md](THIRD_PARTY.md).
