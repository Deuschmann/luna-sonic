"""Estimate a drill landmark from ego RGB and encoder/IMU camera poses."""
from collections import deque

import cv2
import numpy as np


def yellow_drill(rgb, prior_battery=None):
    """Find the compact yellow head and battery of the upright drill."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (19, 130, 65), (44, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    blobs = [(c, int(s[4])) for s, c in zip(stats[1:], centers[1:])
             if s[0] > 3 and s[1] > 2 and s[0]+s[2] < rgb.shape[1]-3
             and s[1]+s[3] < rgb.shape[0]-2 and s[2] >= 6 and s[3] >= 6
             and .35 <= s[2]/s[3] <= 3. and s[4] >= 22]
    matches = [(battery_area+head_area, battery, head)
               for battery, battery_area in blobs for head, head_area in blobs
               if 1.2*max(4., np.sqrt(head_area)*.4) < battery[1]-head[1] < 170
               and abs(battery[0]-head[0]) < .65*(battery[1]-head[1])
               and .17 <= head_area/battery_area <= 3.]
    if matches:
        _, battery, head = max(matches, key=lambda match: match[0])
        return battery, head
    if prior_battery is not None:
        nearby = [(np.linalg.norm(c-prior_battery), c) for c, area in blobs if area >= 55
                  and np.linalg.norm(c-prior_battery) < 60.]
        if nearby:
            return min(nearby, key=lambda item: item[0])[1], None
    return None


def triangulate(rays):
    if len(rays) < 3:
        return None
    origins, directions = (np.asarray(values) for values in zip(*rays))
    if np.ptp(origins[:, 0]) < .23 and np.ptp(origins[:, 1]) < .23:
        return None
    normal = np.eye(3)-directions[:, :, None]*directions[:, None, :]
    total = normal.sum(axis=0)
    if np.linalg.cond(total) > 700:
        return None
    point = np.linalg.solve(total, (normal @ origins[:, :, None]).sum(axis=0)[:, 0])
    if np.any(np.sum((point-origins)*directions, axis=1) <= 0.):
        return None
    residual = np.linalg.norm((normal @ (point-origins)[:, :, None])[:, :, 0], axis=1)
    if np.quantile(residual, .8) > .045:
        return None
    return point


class DrillLandmark:
    def __init__(self):
        self.views = (deque(maxlen=24), deque(maxlen=24))
        self.reference = None
        self.pixel = None
        self.last_battery = None
        self.update_tick = None
        self.estimate = None

    def update(self, rgb, origin, rotation, inverse_intrinsics, tick):
        prior = self.last_battery if self.update_tick is not None and tick-self.update_tick < 100 else None
        pixels = yellow_drill(rgb, prior)
        self.pixel = None if pixels is None else pixels[0]
        if pixels is None:
            return
        self.last_battery = pixels[0]
        self.update_tick = tick
        if self.reference is not None and np.linalg.norm(origin-self.reference) < .045:
            return
        self.reference = origin.copy()
        for pixel, views in zip(pixels, self.views):
            if pixel is None:
                continue
            direction = rotation @ inverse_intrinsics @ np.r_[pixel, 1.]
            views.append((origin.copy(), direction/np.linalg.norm(direction)))
        battery, head = map(triangulate, self.views)
        if battery is not None and head is not None and .07 < head[2]-battery[2] < .28:
            # The handle lies between head and battery; target its lower section.
            self.estimate = .65*battery+.35*head
        elif battery is not None and self.estimate is None and np.linalg.norm(origin-self.views[0][0][0]) > .39:
            self.estimate = battery + [0., 0., .05]
