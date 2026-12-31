# Putting it into a shop

## 1. The computer

Any 64-bit Linux, Windows or macOS machine with Python 3.11 or newer. No graphics card is needed.
One camera at 5 frames a second used about 70% of one core of a 2.1 GHz server processor, so plan
one core per camera. An ARM board such as a Raspberry Pi was not tested.

## 2. The camera

Use the camera's second stream (often called substream) at about 1280x720. Mount it high and look
down at the door at an angle, so that feet can be seen on the sill. Avoid pointing it at a bright
glass door if you can.

## 3. The shop file

```bash
cp configs/example.yaml configs/shop.yaml
shopfloor calibrate "rtsp://user:password@192.168.1.20:554/stream2" --minutes 15
```

Run `calibrate` at a busy hour. It learns how tall people look at each distance and prints one line
for the file. Then open the dashboard, go to **Set up**, load a still and draw the door line and the
areas. Copy the text into `configs/shop.yaml`.

## 4. Start

```bash
export SHOPFLOOR_PASSWORD=choose-a-long-one     # user name: shop
docker compose up -d
```

The dashboard is on port 8000. Keep it inside the shop's network or put it behind a VPN or a reverse
proxy with HTTPS. The password travels unencrypted over plain HTTP.

If a camera sends no picture for two minutes (`camera_off_seconds`), an alert says so, because a day with
a dead camera otherwise looks like a quiet day. Alerts are sent to the webhook up to four times if the
connection is down.

## 5. Check the counts before anyone relies on them

Count by hand for half an hour, compare, and move the line if needed. Every door is different. The
accuracy in the README belongs to one camera in one building.

## 6. Tell people

Counting without identifying is the gentle option, but filming people is still regulated in most
countries. Put up a notice, and ask a local adviser what applies (GDPR in the EU, the DPDP Act in
India, PDPL in Saudi Arabia).

## A public demo

`shopfloor demo` needs no camera and holds no personal data. The Docker image starts it by default,
so it can run on any host that accepts a Dockerfile, for example Render or Fly.io.
