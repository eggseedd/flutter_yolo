import 'package:flutter/material.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';
import 'services/queue_detector.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'YOLO Realtime Detection',
      theme: ThemeData.dark(),
      home: const YOLODetection(),
    );
  }
}

class YOLODetection extends StatefulWidget {
  const YOLODetection({super.key});

  @override
  State<YOLODetection> createState() => _YOLODetectionState();
}

class _YOLODetectionState extends State<YOLODetection> {
  List<YOLOResult> _detections = [];
  double _fps = 0;
  late QueueDetector _queueDetector;
  QueueMetrics? _queueMetrics;

  @override
  void initState() {
    super.initState();
    _queueDetector = QueueDetector();
  }

  @override
  void dispose() {
    _queueDetector.reset();
    super.dispose();
  }

  String _formatDuration(Duration d) {
    if (d.inSeconds < 60) {
      return '${d.inSeconds}s';
    }
    final minutes = d.inMinutes;
    final seconds = d.inSeconds % 60;
    return '$minutes:${seconds.toString().padLeft(2, '0')}';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        backgroundColor: Colors.black54,
        title: Text('Queue: ${_queueMetrics?.queueDepth ?? 0} people'),
        actions: [
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: Center(
              child: Text(
                '${_fps.toStringAsFixed(1)} FPS',
                style: const TextStyle(color: Colors.greenAccent),
              ),
            ),
          ),
        ],
      ),
      body: Stack(
        children: [
          YOLOView(
            modelPath: 'assets/models/yolo11n_int8.tflite',
            confidenceThreshold: 0.5,
            iouThreshold: 0.45,
            lensFacing: LensFacing.back,
            showOverlays: true,
            onResult: (results) {
              setState(() {
                _detections = results;
                _queueMetrics = _queueDetector.analyzeQueue(results);
              });
            },
            onPerformanceMetrics: (metrics) {
              setState(() => _fps = metrics.fps);
            },
          ),
          // Queue metrics overlay
          if (_queueMetrics != null)
            Positioned(
              bottom: 20,
              left: 20,
              child: Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: Colors.black87,
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(color: Colors.greenAccent, width: 2),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const Icon(Icons.people, color: Colors.greenAccent, size: 24),
                        const SizedBox(width: 8),
                        Text(
                          '${_queueMetrics!.queueDepth} in queue',
                          style: const TextStyle(
                            color: Colors.greenAccent,
                            fontSize: 18,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const Icon(Icons.schedule, color: Colors.orange, size: 20),
                        const SizedBox(width: 8),
                        Text(
                          'Est. wait: ${_formatDuration(_queueMetrics!.estimatedWaitTime)}',
                          style: const TextStyle(
                            color: Colors.orange,
                            fontSize: 16,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const Icon(Icons.speed, color: Colors.lightBlue, size: 20),
                        const SizedBox(width: 8),
                        Text(
                          'Velocity: ${_queueMetrics!.avgQueueVelocity.toStringAsFixed(1)} px/f',
                          style: const TextStyle(
                            color: Colors.lightBlue,
                            fontSize: 14,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const Icon(Icons.verified, color: Colors.cyan, size: 20),
                        const SizedBox(width: 8),
                        Text(
                          'Conf: ${(_queueMetrics!.confidenceScore * 100).toStringAsFixed(1)}%',
                          style: const TextStyle(
                            color: Colors.cyan,
                            fontSize: 14,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }
}