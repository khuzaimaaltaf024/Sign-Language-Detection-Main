import { View, Text, StyleSheet, TouchableOpacity, Dimensions, Alert, ActivityIndicator, Platform, ScrollView } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Phone, PhoneOff, Mic, MicOff, Video as VideoIcon, VideoOff, MessageSquare, Camera, Zap, Play, Square, CheckCircle, AlertCircle } from 'lucide-react-native';
import { useState, useRef, useEffect } from 'react';
import { CameraView, CameraType, useCameraPermissions } from 'expo-camera';
import { useHttpRealtimeRecognition } from '../../hooks/useHttpRealtimeRecognition';
import { signLanguageAPI } from '../../lib/signLanguageAPI';

// Check if running on web
const isWeb = Platform.OS === 'web';

// Helper function to format confidence percentage
const formatConfidence = (confidence: number): string => {
  return `${Math.round(confidence * 100)}%`;
};

const { width } = Dimensions.get('window');

export default function CallScreen() {
  const [isMuted, setIsMuted] = useState(false);
  const [isVideoOn, setIsVideoOn] = useState(true);
  const [isCallActive, setIsCallActive] = useState(false);
  const [facing, setFacing] = useState<CameraType>('front');
  const [cameraPermission, requestCameraPermission] = useCameraPermissions();
  const [selectedLanguage, setSelectedLanguage] = useState('asl');
  const [supportedLanguages, setSupportedLanguages] = useState<Record<string, string>>({});

  // Use the HTTP-based real-time recognition hook
  const {
    realtimeState,
    latestTranslation,
    translationHistory,
    isBackendConnected,
    startRealtime,
    stopRealtime,
    clearHistory,
    clearError,
    checkBackendConnection,
    cameraRef,
  } = useHttpRealtimeRecognition();

  // Combined permission check (only camera needed for frame capture)
  const hasAllPermissions = cameraPermission?.granted;

  // Check backend connection and load supported languages on mount
  useEffect(() => {
    const initializeBackend = async () => {
      try {
        await checkBackendConnection();
        const languages = await signLanguageAPI.getSupportedLanguages();
        setSupportedLanguages(languages.supported_languages);
      } catch (error) {
        console.error('Failed to initialize backend:', error);
      }
    };

    initializeBackend();
  }, [checkBackendConnection]);

  // Handle real-time recognition
  const handleStartRealtime = async () => {
    if (!isBackendConnected) {
      Alert.alert('Not Connected', 'Backend is not connected');
      return;
    }

    const success = await startRealtime(selectedLanguage, 500); // HTTP polling: 500ms interval (capture more frequently)
    if (!success) {
      Alert.alert('Failed', 'Could not start real-time recognition');
    }
  };

  const handleStopRealtime = () => {
    stopRealtime();
  };

  return (
    <SafeAreaView style={styles.container} edges={['top']}>
      <View style={styles.header}>
        <Text style={styles.title}>Video Call</Text>
      </View>

      {!isCallActive ? (
        <View style={styles.setupContainer}>
          <View style={styles.previewContainer}>
            {isWeb ? (
              <View style={styles.preview}>
                <Camera size={48} color="#9CA3AF" />
                <Text style={styles.previewText}>Camera not available on web</Text>
                <Text style={[styles.previewText, { fontSize: 12, marginTop: 8 }]}>
                  Please use Expo Go app on your phone to test camera features
                </Text>
              </View>
            ) : !isVideoOn ? (
              <View style={styles.preview}>
                <VideoOff size={48} color="#6B7280" />
                <Text style={styles.previewText}>Camera is off</Text>
                <Text style={[styles.previewText, { fontSize: 12, marginTop: 8 }]}>
                  Turn on camera to see preview
                </Text>
              </View>
            ) : hasAllPermissions ? (
              <CameraView
                ref={cameraRef}
                style={styles.preview}
                facing={facing}
                onCameraReady={() => console.log('Camera ready')}
              >
                <View style={styles.cameraOverlay}>
                  <TouchableOpacity
                    style={styles.flipButton}
                    onPress={() => setFacing(current => (current === 'back' ? 'front' : 'back'))}
                  >
                    <Camera size={20} color="#FFFFFF" />
                  </TouchableOpacity>
                </View>
              </CameraView>
            ) : (
              <View style={styles.preview}>
                <Text style={styles.previewText}>Camera Permission Required</Text>
                <TouchableOpacity
                  style={styles.permissionButton}
                  onPress={requestCameraPermission}
                >
                  <Text style={styles.permissionButtonText}>Grant Permission</Text>
                </TouchableOpacity>
              </View>
            )}
          </View>

          <View style={styles.setupInfo}>
            <Text style={styles.setupTitle}>Ready to connect</Text>
            <Text style={styles.setupDescription}>
              {isWeb
                ? 'Open this app in Expo Go on your phone to use camera features'
                : 'Start a video call with real-time sign language translation'}
            </Text>
          </View>

          <TouchableOpacity
            style={[styles.startCallButton, { marginBottom: 16 }]}
            onPress={() => setIsCallActive(true)}
          >
            <Phone size={24} color="#FFFFFF" strokeWidth={2} />
            <Text style={styles.startCallText}>Start Call</Text>
          </TouchableOpacity>

          <View style={styles.setupControls}>
            <TouchableOpacity
              style={styles.toggleButton}
              onPress={() => setIsVideoOn(!isVideoOn)}
            >
              {isVideoOn ? (
                <VideoIcon size={24} color="#4F46E5" strokeWidth={2} />
              ) : (
                <VideoOff size={24} color="#6B7280" strokeWidth={2} />
              )}
              <Text style={styles.toggleText}>
                {isVideoOn ? 'Camera On' : 'Camera Off'}
              </Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.toggleButton}
              onPress={() => setIsMuted(!isMuted)}
            >
              {!isMuted ? (
                <Mic size={24} color="#4F46E5" strokeWidth={2} />
              ) : (
                <MicOff size={24} color="#6B7280" strokeWidth={2} />
              )}
              <Text style={styles.toggleText}>
                {isMuted ? 'Muted' : 'Microphone'}
              </Text>
            </TouchableOpacity>
          </View>
        </View>
      ) : (
        <View style={styles.activeCallContainer}>
          <View style={styles.remoteVideoContainer}>
            {/* Main camera view for sign language recognition */}
            {hasAllPermissions ? (
              <CameraView
                ref={cameraRef}
                style={styles.remoteVideo}
                facing={facing}
                onCameraReady={() => console.log('Active call camera ready')}
              >
                <View style={styles.cameraOverlay}>
                  <TouchableOpacity
                    style={styles.flipButton}
                    onPress={() => setFacing(current => (current === 'back' ? 'front' : 'back'))}
                  >
                    <Camera size={20} color="#FFFFFF" />
                  </TouchableOpacity>
                </View>
              </CameraView>
            ) : (
              <View style={styles.remoteVideo}>
                <Text style={styles.remoteVideoText}>Camera Permission Required</Text>
              </View>
            )}

            <View style={styles.translationOverlay}>
              <View style={styles.overlayCard}>
                <View style={styles.overlayHeader}>
                  <Text style={styles.overlayTitle}>Live Translation</Text>
                  <View style={[styles.statusIndicator, realtimeState.isActive && styles.statusActive]}>
                    {realtimeState.isProcessing ? (
                      <ActivityIndicator size={12} color="#10B981" />
                    ) : (
                      <Zap size={12} color={realtimeState.isActive ? "#10B981" : "#6B7280"} />
                    )}
                  </View>
                  <View style={[styles.connectionIndicator, isBackendConnected && styles.connectionActive]}>
                    <Text style={styles.connectionText}>
                      {isBackendConnected ? '🟢 Connected' : '🔴 Offline'}
                    </Text>
                  </View>
                </View>

                {realtimeState.error && (
                  <View style={styles.errorContainer}>
                    <AlertCircle size={16} color="#EF4444" />
                    <Text style={styles.errorText}>{realtimeState.error}</Text>
                    <TouchableOpacity onPress={clearError} style={styles.clearErrorButton}>
                      <Text style={styles.clearErrorText}>×</Text>
                    </TouchableOpacity>
                  </View>
                )}

                <Text style={styles.overlayText}>
                  {latestTranslation ?
                    `"${latestTranslation.text}" (${formatConfidence(latestTranslation.confidence)})` :
                    realtimeState.isActive ? 'Listening for signs...' :
                      'Press play to start real-time recognition'
                  }
                </Text>

                {latestTranslation && (
                  <View style={styles.translationDetails}>
                    <Text style={styles.detailText}>
                      Language: {supportedLanguages[latestTranslation.language] || latestTranslation.language}
                    </Text>
                    <Text style={styles.detailText}>
                      Frames: {realtimeState.frameCount}
                    </Text>
                  </View>
                )}

                <View style={styles.translationModes}>
                  <View style={styles.modeIndicator}>
                    <Text style={styles.modeText}>Real-time</Text>
                  </View>
                  <View style={styles.modeIndicator}>
                    <Text style={styles.modeText}>Language: {supportedLanguages[selectedLanguage] || selectedLanguage.toUpperCase()}</Text>
                  </View>
                </View>
              </View>
            </View>
          </View>

          <View style={styles.localVideoContainer}>
            <View style={styles.localVideo}>
              <Text style={styles.localVideoText}>
                {realtimeState.isActive ? '🟢 LIVE' : 'Ready'}
              </Text>
            </View>
          </View>

          <View style={styles.callControls}>
            <TouchableOpacity
              style={[styles.controlButton, isMuted && styles.controlButtonActive]}
              onPress={() => setIsMuted(!isMuted)}
            >
              {isMuted ? (
                <MicOff size={24} color="#FFFFFF" strokeWidth={2} />
              ) : (
                <Mic size={24} color="#FFFFFF" strokeWidth={2} />
              )}
            </TouchableOpacity>

            <TouchableOpacity
              style={[styles.controlButton, !isVideoOn && styles.controlButtonActive]}
              onPress={() => setIsVideoOn(!isVideoOn)}
            >
              {isVideoOn ? (
                <VideoIcon size={24} color="#FFFFFF" strokeWidth={2} />
              ) : (
                <VideoOff size={24} color="#FFFFFF" strokeWidth={2} />
              )}
            </TouchableOpacity>

            <TouchableOpacity
              style={[styles.controlButton, realtimeState.isActive && styles.controlButtonActive]}
              onPress={realtimeState.isActive ? handleStopRealtime : handleStartRealtime}
              disabled={!isBackendConnected}
            >
              {realtimeState.isActive ? (
                <Square size={24} color="#FFFFFF" strokeWidth={2} />
              ) : (
                <Play size={24} color="#FFFFFF" strokeWidth={2} />
              )}
            </TouchableOpacity>

            <TouchableOpacity style={styles.controlButton}>
              <MessageSquare size={24} color="#FFFFFF" strokeWidth={2} />
            </TouchableOpacity>

            <TouchableOpacity
              style={[styles.controlButton, styles.endCallButton]}
              onPress={() => {
                stopRealtime();
                setIsCallActive(false);
              }}
            >
              <PhoneOff size={24} color="#FFFFFF" strokeWidth={2} />
            </TouchableOpacity>
          </View>
        </View>
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#111827',
  },
  header: {
    paddingHorizontal: 20,
    paddingVertical: 16,
  },
  title: {
    fontSize: 28,
    fontWeight: '700',
    color: '#FFFFFF',
    marginTop: 10, // Added space from status bar
    marginBottom: 0,
  },
  setupContainer: {
    flex: 1,
    justifyContent: 'center', // Center vertically
    paddingHorizontal: 20,
  },
  previewContainer: {
    alignItems: 'center',
    marginBottom: 16, // Reduced from 20
  },
  preview: {
    width: width - 100, // Reduced width to save height (width - 100)
    height: (width - 100) * 1.33,
    borderRadius: 24,
    backgroundColor: '#1F2937',
    justifyContent: 'center',
    alignItems: 'center',
    overflow: 'hidden',
  },
  cameraOverlay: {
    position: 'absolute',
    top: 16,
    right: 16,
  },
  flipButton: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: 'rgba(0, 0, 0, 0.5)',
    justifyContent: 'center',
    alignItems: 'center',
  },
  permissionButton: {
    marginTop: 16,
    paddingVertical: 12,
    paddingHorizontal: 24,
    backgroundColor: '#4F46E5',
    borderRadius: 12,
  },
  permissionButtonText: {
    color: '#FFFFFF',
    fontWeight: '600',
    fontSize: 14,
  },
  previewText: {
    fontSize: 16,
    color: '#9CA3AF',
    fontWeight: '500',
  },
  setupInfo: {
    alignItems: 'center',
    marginBottom: 16, // Reduced from 20
  },
  setupTitle: {
    fontSize: 24,
    fontWeight: '700',
    color: '#FFFFFF',
    marginBottom: 4,
  },
  setupDescription: {
    fontSize: 14,
    color: '#9CA3AF',
    textAlign: 'center',
    lineHeight: 20,
  },
  setupControls: {
    flexDirection: 'row',
    justifyContent: 'center',
    gap: 16,
    marginBottom: 32, // Increased from 10 to clear nav bar
  },
  toggleButton: {
    alignItems: 'center',
    padding: 12, // Reduced from 16
    borderRadius: 16,
    backgroundColor: '#1F2937',
    minWidth: 100, // Reduced from 120
  },
  toggleText: {
    fontSize: 11, // Reduced from 12
    color: '#E5E7EB',
    marginTop: 6, // Reduced from 8
    fontWeight: '500',
  },
  startCallButton: {
    flexDirection: 'row',
    backgroundColor: '#10B981',
    paddingVertical: 16,
    paddingHorizontal: 32,
    borderRadius: 16,
    alignItems: 'center',
    justifyContent: 'center',
    gap: 12,
  },
  startCallText: {
    fontSize: 18,
    fontWeight: '600',
    color: '#FFFFFF',
  },
  activeCallContainer: {
    flex: 1,
  },
  remoteVideoContainer: {
    flex: 1,
    position: 'relative',
  },
  remoteVideo: {
    flex: 1,
    backgroundColor: '#1F2937',
    justifyContent: 'center',
    alignItems: 'center',
  },
  remoteVideoText: {
    fontSize: 18,
    color: '#9CA3AF',
    fontWeight: '500',
  },
  translationOverlay: {
    position: 'absolute',
    bottom: 20,
    left: 20,
    right: 20,
  },
  overlayCard: {
    backgroundColor: 'rgba(17, 24, 39, 0.9)',
    padding: 16,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: 'rgba(255, 255, 255, 0.1)',
  },
  overlayHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 8,
  },
  overlayTitle: {
    fontSize: 12,
    fontWeight: '600',
    color: '#9CA3AF',
    textTransform: 'uppercase',
    letterSpacing: 0.5,
  },
  statusIndicator: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 12,
    backgroundColor: 'rgba(107, 114, 128, 0.2)',
  },
  statusActive: {
    backgroundColor: 'rgba(16, 185, 129, 0.2)',
  },
  translationModes: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 12,
    gap: 8,
  },
  modeIndicator: {
    flex: 1,
    paddingVertical: 6,
    paddingHorizontal: 12,
    backgroundColor: 'rgba(79, 70, 229, 0.2)',
    borderRadius: 8,
    alignItems: 'center',
  },
  modeText: {
    fontSize: 10,
    color: '#A5B4FC',
    fontWeight: '500',
  },
  overlayText: {
    fontSize: 16,
    color: '#FFFFFF',
    lineHeight: 24,
  },
  localVideoContainer: {
    position: 'absolute',
    top: 80,
    right: 20,
    width: 120,
    height: 160,
    borderRadius: 16,
    overflow: 'hidden',
    borderWidth: 2,
    borderColor: '#4F46E5',
  },
  localVideo: {
    flex: 1,
    backgroundColor: '#374151',
    justifyContent: 'center',
    alignItems: 'center',
  },
  localVideoText: {
    fontSize: 12,
    color: '#9CA3AF',
    fontWeight: '500',
  },
  callControls: {
    flexDirection: 'row',
    justifyContent: 'center',
    gap: 20,
    paddingVertical: 32,
    paddingHorizontal: 20,
  },
  controlButton: {
    width: 56,
    height: 56,
    borderRadius: 28,
    backgroundColor: '#374151',
    justifyContent: 'center',
    alignItems: 'center',
  },
  controlButtonActive: {
    backgroundColor: '#EF4444',
  },
  endCallButton: {
    backgroundColor: '#DC2626',
  },
  connectionIndicator: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 12,
    backgroundColor: 'rgba(239, 68, 68, 0.2)',
  },
  connectionActive: {
    backgroundColor: 'rgba(16, 185, 129, 0.2)',
  },
  connectionText: {
    fontSize: 10,
    color: '#EF4444',
    fontWeight: '500',
  },
  errorContainer: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: 'rgba(239, 68, 68, 0.1)',
    padding: 8,
    borderRadius: 8,
    marginBottom: 8,
    gap: 8,
  },
  errorText: {
    flex: 1,
    fontSize: 12,
    color: '#EF4444',
  },
  clearErrorButton: {
    width: 20,
    height: 20,
    borderRadius: 10,
    backgroundColor: 'rgba(239, 68, 68, 0.2)',
    justifyContent: 'center',
    alignItems: 'center',
  },
  clearErrorText: {
    fontSize: 14,
    color: '#EF4444',
    fontWeight: 'bold',
  },
  translationDetails: {
    marginTop: 8,
    padding: 8,
    backgroundColor: 'rgba(79, 70, 229, 0.1)',
    borderRadius: 8,
    gap: 4,
  },
  detailText: {
    fontSize: 11,
    color: '#A5B4FC',
  },
});
