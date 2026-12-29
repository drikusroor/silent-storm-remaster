#pragma once
#if defined(__APPLE__)
#include <cmath>
namespace S2Platform {
// Trackpad camera gestures. SDL reports neither rotation nor whether a scroll came from a
// trackpad, so a Cocoa event monitor collects them between two input pumps.
struct TrackpadGesture {
  float panX = 0, panY = 0; // window points, in the direction the content follows
  float zoom = 0;           // log of the finger distance ratio, positive when spreading
  float yaw = 0;            // radians, positive clockwise
  explicit operator bool() const { return panX || panY || zoom || yaw; }
  void Pinch(double magnification) {
    if (magnification > -0.9) zoom += static_cast<float>(std::log1p(magnification));
  }
  // Cocoa reports counterclockwise degrees.
  void Twist(double degrees) { yaw -= static_cast<float>(degrees * 3.14159265358979323846 / 180); }
};
void StartTrackpad();
void StopTrackpad();
// scrollPans turns two-finger scrolling into panning; mouse wheels always stay wheels.
void EnableTrackpad(bool pinchAndTwist, bool scrollPans);
TrackpadGesture TakeTrackpadGesture();
void AddTrackpadGesture(const TrackpadGesture& gesture);
}
#endif
