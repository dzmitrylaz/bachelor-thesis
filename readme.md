# Thesis Room Localization

This project implements a known-room localization system based on:

1. room reference image database
2. ORB feature matching for reference retrieval
3. approximate pose anchors for each reference image
4. later: pose estimation and tracking
5. later: 3D room visualization


## Coordinate system
- origin: chosen room floor corner
- X: along one wall
- Y: along adjacent wall
- Z: upward
- units: meters