#include "MacTrackpad.h"
#include "Platform.h"
#import <Cocoa/Cocoa.h>

namespace {
id monitor = nil;
bool gestures = false, scrollPans = false, panning = false;
S2Platform::TrackpadGesture pending;

NSEvent* Observe(NSEvent* event) {
  if (event.window != (__bridge NSWindow*)S2Platform::NativeWindow()) return event;
  switch (event.type) {
    case NSEventTypeMagnify:
      if (gestures) pending.Pinch(event.magnification);
      return event;
    case NSEventTypeRotate:
      if (gestures) pending.Twist(event.rotation);
      return event;
    case NSEventTypeScrollWheel: {
      // Only finger scrolling has phases. A scroll keeps the meaning it began with.
      if (event.phase & (NSEventPhaseMayBegin | NSEventPhaseBegan)) panning = scrollPans;
      const bool fingers = event.phase != NSEventPhaseNone, coasting = event.momentumPhase != NSEventPhaseNone;
      if (!panning || !event.hasPreciseScrollingDeltas || (!fingers && !coasting)) return event;
      if (fingers) {
        pending.panX += static_cast<float>(event.scrollingDeltaX);
        pending.panY += static_cast<float>(event.scrollingDeltaY);
      }
      return nil;
    }
    default:
      return event;
  }
}
}

void S2Platform::StartTrackpad() {
  if (monitor) return;
  monitor = [NSEvent addLocalMonitorForEventsMatchingMask:
      NSEventMaskMagnify | NSEventMaskRotate | NSEventMaskScrollWheel
      handler:^NSEvent*(NSEvent* event) { return Observe(event); }];
#if !__has_feature(objc_arc)
  [monitor retain];
#endif
}
void S2Platform::StopTrackpad() {
  if (monitor) {
    [NSEvent removeMonitor:monitor];
#if !__has_feature(objc_arc)
    [monitor release];
#endif
  }
  monitor = nil;
  pending = {};
  gestures = scrollPans = panning = false;
}
void S2Platform::EnableTrackpad(bool pinchAndTwist, bool pans) {
  gestures = pinchAndTwist;
  scrollPans = pans;
}
S2Platform::TrackpadGesture S2Platform::TakeTrackpadGesture() {
  const TrackpadGesture result = pending;
  pending = {};
  return result;
}
void S2Platform::AddTrackpadGesture(const TrackpadGesture& gesture) {
  pending.panX += gesture.panX;
  pending.panY += gesture.panY;
  pending.zoom += gesture.zoom;
  pending.yaw += gesture.yaw;
}
