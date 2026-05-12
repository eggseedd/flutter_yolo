import 'dart:math';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

class PersonDetection {
  final int id;
  final double x;
  final double y;
  final double width;
  final double height;
  final double confidence;

  PersonDetection({
    required this.id,
    required this.x,
    required this.y,
    required this.width,
    required this.height,
    required this.confidence,
  });

  double get centerX => x + width / 2;
  double get centerY => y + height / 2;

  double distanceTo(PersonDetection other) {
    final dx = centerX - other.centerX;
    final dy = centerY - other.centerY;
    double result = sqrt(dx * dx + dy * dy);
    return result;
  }
}

class QueueMetrics {
  final int queueDepth;
  final double avgQueueVelocity;
  final Duration estimatedWaitTime;
  final List<PersonDetection> people;
  final double confidenceScore;

  QueueMetrics({
    required this.queueDepth,
    required this.avgQueueVelocity,
    required this.estimatedWaitTime,
    required this.people,
    required this.confidenceScore,
  });
}

class QueueDetector {
  static const String personClass = 'person';
  static const double personConfidenceThreshold = 0.5;
  static const double matchingDistance = 100.0; // pixels
  static const int processingTimePerPerson = 3; // seconds

  final Map<int, List<PersonDetection>> _trackingHistory = {};
  final Map<int, int> _lastFrameForTrackId = {};
  int _nextId = 0;
  int _frameCount = 0;

  QueueMetrics analyzeQueue(List<YOLOResult> detections) {
    _frameCount++;

    // Filter for person class detections
    final personDetections = detections
        .where((d) => d.className == personClass && d.confidence >= personConfidenceThreshold)
        .toList();

    // Track people across frames
    final currentPeople = _trackPeople(personDetections);

    // Calculate metrics
    final queueDepth = currentPeople.length;
    final velocity = _calculateAverageVelocity(currentPeople);
    final waitTime = _estimateWaitTime(queueDepth, velocity);
    final confidence = personDetections.isNotEmpty
        ? personDetections.map((d) => d.confidence).reduce((a, b) => a + b) / personDetections.length
        : 0.0;

    return QueueMetrics(
      queueDepth: queueDepth,
      avgQueueVelocity: velocity,
      estimatedWaitTime: waitTime,
      people: currentPeople,
      confidenceScore: confidence,
    );
  }

  List<PersonDetection> _trackPeople(List<YOLOResult> detections) {
    final currentPeople = <PersonDetection>[];
    final matched = <int>{};

    // Try to match detections to existing tracks
    for (final detection in detections) {
      int? bestTrackId;
      double bestDistance = matchingDistance;

      for (final trackId in _trackingHistory.keys) {
        if (matched.contains(trackId)) continue;

        final lastPosition = _trackingHistory[trackId]?.last;
        if (lastPosition != null) {
          final det = PersonDetection(
            id: -1,
            x: detection.boundingBox.left,
            y: detection.boundingBox.top,
            width: detection.boundingBox.width,
            height: detection.boundingBox.height,
            confidence: detection.confidence,
          );

          final distance = lastPosition.distanceTo(det);

          if (distance < bestDistance) {
            bestDistance = distance;
            bestTrackId = trackId;
          }
        }
      }

      // Create or update track
      final person = PersonDetection(
        id: bestTrackId ?? _nextId++,
        x: detection.boundingBox.left,
        y: detection.boundingBox.top,
        width: detection.boundingBox.width,
        height: detection.boundingBox.height,
        confidence: detection.confidence,
      );

      _trackingHistory.putIfAbsent(person.id, () => []).add(person);
      _lastFrameForTrackId[person.id] = _frameCount;
      currentPeople.add(person);
      matched.add(person.id);
    }

    // Clean up old tracks (not detected in last 30 frames)
    final tracksToRemove = _trackingHistory.keys
        .where((id) => !matched.contains(id) && (_frameCount - _getLastFrameForTrack(id) > 30))
        .toList();

    for (final id in tracksToRemove) {
      _trackingHistory.remove(id);
    }

    return currentPeople;
  }

  int _getLastFrameForTrack(int trackId) {
    return _lastFrameForTrackId[trackId] ?? 0;
  }

  double _calculateAverageVelocity(List<PersonDetection> currentPeople) {
    if (currentPeople.length < 2) return 0.0;

    double totalVelocity = 0.0;
    int countVelocities = 0;

    for (final person in currentPeople) {
      final history = _trackingHistory[person.id];
      if (history != null && history.length >= 2) {
        final lastPos = history[history.length - 2];
        final currentPos = history.last;
        final distance = lastPos.distanceTo(currentPos);
        totalVelocity += distance;
        countVelocities++;
      }
    }

    return countVelocities > 0 ? totalVelocity / countVelocities : 0.0;
  }

  Duration _estimateWaitTime(int queueDepth, double velocity) {
    // Base wait time: each person takes processingTimePerPerson seconds
    // Subtract time based on queue movement velocity
    int baseWaitSeconds = queueDepth * processingTimePerPerson;

    // If queue is moving, reduce wait time
    // Higher velocity = lower wait time
    if (velocity > 0) {
      final velocityFactor = (velocity / matchingDistance).clamp(0.0, 1.0);
      baseWaitSeconds = (baseWaitSeconds * (1.0 - velocityFactor * 0.3)).toInt();
    }

    return Duration(seconds: baseWaitSeconds.clamp(0, baseWaitSeconds));
  }

  void reset() {
    _trackingHistory.clear();
    _lastFrameForTrackId.clear();
    _nextId = 0;
    _frameCount = 0;
  }
}
