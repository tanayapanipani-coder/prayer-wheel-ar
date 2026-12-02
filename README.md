# Prayer Wheel AR

A Tibetan prayer wheel shrine in web AR. Open the page on a phone, point at open floor, and the
shrine stands on the floor and stays put while you walk around it. Swipe across the drum to spin it;
it coasts and slows like a real prayer wheel (drum inertia, contact friction, bearing friction).

Spin it by sweeping your hand across the drum in front of the camera (Google MediaPipe hand
tracking, starts with the camera; toggle with **Hand: on/off**) or by swiping a finger across the
drum on screen.

- Live: https://tanayapanipani-coder.github.io/prayer-wheel-ar/
- QR code: https://tanayapanipani-coder.github.io/prayer-wheel-ar/qr.html
- Desktop demo (no camera): https://tanayapanipani-coder.github.io/prayer-wheel-ar/?demo=1

Built with three.js and the 8th Wall XR Engine (Distributed Engine Binary by Niantic Spatial, Inc.,
used under its license: https://github.com/8thwall/engine/blob/main/LICENSE). Optional hand
tracking uses Google MediaPipe.
