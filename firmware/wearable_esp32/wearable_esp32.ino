/**
 * HealzU Wearable ESP32 Telemetry Node (Team v5)
 *
 * Hardware (STRICT — NO TMP117):
 *   - MAX30102 (I2C 0x57): Heart Rate (BPM) & SpO2 (%)
 *   - MPU6050  (I2C 0x68): 3-axis Accelerometer (ax, ay, az) & Jerk (m/s^3)
 *   - MAX9814  (ADC GPIO34): Microphone RMS envelope & vocalization burst
 *
 * Streams JSON telemetry over Wi-Fi to:
 *   FLASK_SERVER_URL + "/api/telemetry/wearable"
 *
 * Required Arduino Libraries:
 *   - SparkFun MAX3010x Pulse and Proximity Sensor Library (MAX30105.h, spo2_algorithm.h)
 *   - Adafruit MPU6050 + Adafruit Unified Sensor
 *   - ArduinoJson (v6/v7)
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <ArduinoJson.h>
#include <MAX30105.h>
#include <spo2_algorithm.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <mbedtls/base64.h>

// ============================================================================
// USER CONFIGURATION
// ============================================================================
const char* WIFI_SSID         = "Error 404 Not Found";
const char* WIFI_PASSWORD     = "Sarvesh123";
const char* FLASK_SERVER_URL  = "http://192.168.1.100:5000";
const char* PATIENT_ID        = "patient_001";

constexpr int MAX9814_ADC_PIN = 34;
constexpr int I2C_SDA_PIN     = 21;
constexpr int I2C_SCL_PIN     = 22;

constexpr uint32_t TELEMETRY_INTERVAL_MS = 250;   // 4 Hz fused packet stream
constexpr int AUDIO_SAMPLE_COUNT         = 128;   // Short window per tick
constexpr float AUDIO_BURST_THRESHOLD    = 0.18f; // Send PCM burst for Scribe when loud

// ============================================================================
// SENSOR OBJECTS & BUFFERS
// ============================================================================
MAX30105 particleSensor;
Adafruit_MPU6050 mpu;

bool max30102Ready = false;
bool mpu6050Ready  = false;

constexpr int SPO2_BUFFER_LEN = 100;
uint32_t irBuffer[SPO2_BUFFER_LEN];
uint32_t redBuffer[SPO2_BUFFER_LEN];
int32_t bufferIdx = 0;

int32_t spo2Value       = 0;
int8_t  validSpO2       = 0;
int32_t heartRate       = 0;
int8_t  validHeartRate  = 0;

float prevAx = 0.0f, prevAy = 0.0f, prevAz = 0.0f;
uint32_t prevAccelMs = 0;
uint32_t lastSendMs  = 0;

// ----------------------------------------------------------------------------
void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start) < 15000) {
    delay(300);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\nWiFi connected! Wearable IP: %s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("\nWiFi connection timed out; will retry.");
  }
}

// ----------------------------------------------------------------------------
void sampleAudio(float& outRms, String& outPcmBase64) {
  int16_t pcm[AUDIO_SAMPLE_COUNT];
  int32_t sumRaw = 0;

  for (int i = 0; i < AUDIO_SAMPLE_COUNT; ++i) {
    int raw = analogRead(MAX9814_ADC_PIN);
    pcm[i] = static_cast<int16_t>(raw);
    sumRaw += raw;
    delayMicroseconds(125); // ~8 kHz sampling
  }

  float mean = static_cast<float>(sumRaw) / AUDIO_SAMPLE_COUNT;
  double sqSum = 0.0;
  for (int i = 0; i < AUDIO_SAMPLE_COUNT; ++i) {
    float centered = (static_cast<float>(pcm[i]) - mean) / 2048.0f;
    sqSum += centered * centered;
    pcm[i] = static_cast<int16_t>(constrain(centered * 32767.0f, -32768.0f, 32767.0f));
  }
  outRms = sqrt(sqSum / AUDIO_SAMPLE_COUNT);

  outPcmBase64 = "";
  if (outRms >= AUDIO_BURST_THRESHOLD) {
    size_t rawLen = sizeof(pcm);
    size_t outLen = 0;
    unsigned char encoded[512];
    if (mbedtls_base64_encode(encoded, sizeof(encoded), &outLen,
                              reinterpret_cast<const unsigned char*>(pcm), rawLen) == 0) {
      encoded[outLen] = '\0';
      outPcmBase64 = String(reinterpret_cast<char*>(encoded));
    }
  }
}

// ----------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== HealzU Wearable ESP32 Booting (MAX30102 + MPU6050 + MAX9814) ===");

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  analogReadResolution(12);

  if (particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    particleSensor.setup(60, 4, 2, 100, 411, 4096);
    max30102Ready = true;
    Serial.println("MAX30102 initialized.");
  } else {
    Serial.println("WARNING: MAX30102 not detected on I2C.");
  }

  if (mpu.begin()) {
    mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
    mpu6050Ready = true;
    Serial.println("MPU6050 initialized.");
  } else {
    Serial.println("WARNING: MPU6050 not detected on I2C.");
  }

  connectWiFi();
  prevAccelMs = millis();
  lastSendMs = millis();
}

// ----------------------------------------------------------------------------
void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }

  // Continuously collect MAX30102 FIFO samples
  if (max30102Ready) {
    particleSensor.check();
    while (particleSensor.available()) {
      redBuffer[bufferIdx] = particleSensor.getFIFORed();
      irBuffer[bufferIdx]  = particleSensor.getFIFOIR();
      particleSensor.nextSample();
      bufferIdx++;
      if (bufferIdx >= SPO2_BUFFER_LEN) {
        maxim_heart_rate_and_oxygen_saturation(
          irBuffer, SPO2_BUFFER_LEN, redBuffer,
          &spo2Value, &validSpO2, &heartRate, &validHeartRate
        );
        // Shift last 75 samples for sliding updates
        for (int i = 25; i < SPO2_BUFFER_LEN; ++i) {
          redBuffer[i - 25] = redBuffer[i];
          irBuffer[i - 25]  = irBuffer[i];
        }
        bufferIdx = 75;
      }
    }
  }

  uint32_t now = millis();
  if ((now - lastSendMs) < TELEMETRY_INTERVAL_MS) {
    delay(10);
    return;
  }
  lastSendMs = now;

  // Read MPU6050 and compute 3-axis jerk
  float ax = 0.0f, ay = 0.0f, az = 0.0f, accelJerk = 0.0f;
  if (mpu6050Ready) {
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);
    ax = a.acceleration.x;
    ay = a.acceleration.y;
    az = a.acceleration.z;
    float dt = max(0.02f, (now - prevAccelMs) / 1000.0f);
    float dA = sqrt(pow(ax - prevAx, 2) + pow(ay - prevAy, 2) + pow(az - prevAz, 2));
    accelJerk = dA / dt;
    prevAx = ax; prevAy = ay; prevAz = az;
    prevAccelMs = now;
  }

  // Sample MAX9814 audio envelope
  float audioRms = 0.0f;
  String audioPcmB64;
  sampleAudio(audioRms, audioPcmB64);

  // Build JSON payload
  JsonDocument doc;
  doc["patient_id"] = PATIENT_ID;
  if (max30102Ready && validHeartRate && heartRate >= 35 && heartRate <= 210) {
    doc["bpm"] = heartRate;
  }
  if (max30102Ready && validSpO2 && spo2Value >= 65 && spo2Value <= 100) {
    doc["spo2"] = spo2Value;
  }
  if (mpu6050Ready) {
    doc["ax"] = ax;
    doc["ay"] = ay;
    doc["az"] = az;
    doc["accel_jerk"] = accelJerk;
  }
  doc["audio_rms"] = audioRms;
  if (audioPcmB64.length() > 0) {
    doc["audio_pcm_b64"] = audioPcmB64;
    doc["audio_sample_rate"] = 8000;
  }

  String body;
  serializeJson(doc, body);

  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    String url = String(FLASK_SERVER_URL) + "/api/telemetry/wearable";
    http.begin(url);
    http.addHeader("Content-Type", "application/json");
    http.setTimeout(1500);
    int code = http.POST(body);
    if (code <= 0) {
      Serial.printf("POST failed: %s\n", http.errorToString(code).c_str());
    }
    http.end();
  }
}
