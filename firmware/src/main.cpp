//firmware ESP32 + MPU6050
#include <Arduino.h>
#include <Wire.h>
#include "freertos/stream_buffer.h"

#if __has_include("wifi_secreto.h")
  #include "wifi_secreto.h"
  #include <WiFi.h>
  #include <ESPmDNS.h>
  #define MODO_WIFI 1
#else
  #include "BluetoothSerial.h"
  #include "esp_bt.h"
  #define MODO_WIFI 0
#endif

//pines y parametros
#define PIN_SDA 21
#define PIN_SCL 22
#define IMU_ADDR 0x68
#define FS_HZ 100
#define BT_NAME "MunequeraIMU"
#define PUERTO_TCP 3333
#define COLA_BYTES 32768
#define LOTE_BYTES 230

//escalas del sensor
const float G = 9.80665f;
const float ACC_LSB = 16384.0f;
const float GYR_LSB = 131.0f;
const float DEG2RAD = 0.017453292519943f;

hw_timer_t *timer = NULL;
volatile uint32_t ticks = 0;
volatile bool hayCliente = false;
uint32_t ultimoTick = 0;
uint8_t whoami = 0;
StreamBufferHandle_t cola = NULL;

TaskHandle_t tareaBucle = NULL;
//temporizador 100 Hz
void IRAM_ATTR onTimer() {
  ticks = ticks + 1;
  if (tareaBucle) {
    BaseType_t despertar = pdFALSE;
    vTaskNotifyGiveFromISR(tareaBucle, &despertar);
    if (despertar) portYIELD_FROM_ISR();
  }
}

//escribir registro
void escribir(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(IMU_ADDR); Wire.write(reg); Wire.write(val); Wire.endTransmission();
}
//leer registro
uint8_t leer(uint8_t reg) {
  Wire.beginTransmission(IMU_ADDR); Wire.write(reg); Wire.endTransmission(false);
  Wire.requestFrom((uint8_t)IMU_ADDR, (uint8_t)1);
  return Wire.available() ? Wire.read() : 0xFF;
}

//configurar MPU6050
bool iniciarIMU() {
  whoami = leer(0x75);
  if (whoami == 0xFF || whoami == 0x00) return false;
  escribir(0x6B, 0x80); delay(100);
  escribir(0x6B, 0x01); delay(50);
  escribir(0x19, 0x09);
  escribir(0x1A, 0x03);
  escribir(0x1B, 0x00);
  escribir(0x1C, 0x00);
  if (whoami != 0x68) escribir(0x1D, 0x03);
  return true;
}

#if MODO_WIFI

//wifi
WiFiServer servidor(PUERTO_TCP);
WiFiClient clienteTCP;

//envio de datos
void tareaEnvio(void *) {
  static uint8_t lote[690];
  uint32_t sinRed = 0;
  uint32_t sinCliente = millis();
  for (;;) {
    if (WiFi.status() != WL_CONNECTED) {
      hayCliente = false;
      if (!sinRed) sinRed = millis();

      if (millis() - sinRed > 40000) ESP.restart();
      static uint32_t ultReintento = 0;
      if (millis() - sinRed > 10000 && millis() - ultReintento > 10000) {
        ultReintento = millis();
        WiFi.disconnect(); WiFi.begin(WIFI_SSID, WIFI_CLAVE);
      }
      vTaskDelay(pdMS_TO_TICKS(500));
      continue;
    }
    sinRed = 0;
    if (hayCliente) sinCliente = millis();

    if (millis() - sinCliente > 180000) ESP.restart();
    if (!clienteTCP || !clienteTCP.connected()) {
      hayCliente = false;
      xStreamBufferReceive(cola, lote, sizeof(lote), 0);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
      WiFiClient nuevo = servidor.accept();
#else
      WiFiClient nuevo = servidor.available();
#endif
      if (nuevo) {
        clienteTCP = nuevo;
        clienteTCP.setNoDelay(true);
        hayCliente = true;
      } else {
        vTaskDelay(pdMS_TO_TICKS(50));
      }
      continue;
    }
    size_t len = xStreamBufferReceive(cola, lote, sizeof(lote), pdMS_TO_TICKS(100));
    size_t env = 0;
    while (env < len && clienteTCP.connected()) {
      size_t w = clienteTCP.write(lote + env, len - env);
      if (w == 0) vTaskDelay(pdMS_TO_TICKS(10)); else env += w;
    }
  }
}

//conexion
void iniciarEnlace() {
  WiFi.mode(WIFI_STA);

  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_CLAVE);
  WiFi.setTxPower(WIFI_POWER_19_5dBm);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) delay(250);
  if (WiFi.status() == WL_CONNECTED) {
    MDNS.begin("munequera");
    MDNS.addService("munequera", "tcp", PUERTO_TCP);
    Serial.printf("# wifi conectado ip=%s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("# wifi NO conectado todavia (revisa nombre/clave en wifi_secreto.h; red de 2.4 GHz)");
  }
  servidor.begin();
}

//estado
void imprimirEstado(uint32_t descartadas) {
  Serial.printf("# wifi ip=%s rssi=%d cliente=%d cola=%u descartadas=%lu temp=%.1f\n",
                WiFi.localIP().toString().c_str(), (int)WiFi.RSSI(), hayCliente ? 1 : 0,
                (unsigned)xStreamBufferBytesAvailable(cola), (unsigned long)descartadas, temperatureRead());
}

#else

//bluetooth
BluetoothSerial SerialBT;

//envio de datos
void tareaEnvio(void *) {
  static uint8_t lote[690];
  for (;;) {
    hayCliente = SerialBT.hasClient();
    size_t len = xStreamBufferReceive(cola, lote, sizeof(lote), pdMS_TO_TICKS(100));
    if (!len) continue;

    while (SerialBT.hasClient() && SerialBT.write(lote, len) == 0) vTaskDelay(pdMS_TO_TICKS(20));
  }
}

//conexion
void iniciarEnlace() {
  SerialBT.begin(BT_NAME);
  esp_bredr_tx_power_set(ESP_PWR_LVL_P9, ESP_PWR_LVL_P9);
  esp_bt_sleep_disable();
}

//estado
void imprimirEstado(uint32_t descartadas) {
  Serial.printf("# bt cliente=%d cola=%u descartadas=%lu temp=%.1f\n", hayCliente ? 1 : 0,
                (unsigned)xStreamBufferBytesAvailable(cola), (unsigned long)descartadas, temperatureRead());
}
#endif

//inicio
void setup() {
  setCpuFrequencyMhz(80);
  tareaBucle = xTaskGetCurrentTaskHandle();
  Serial.begin(921600);
  delay(300);
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  while (!iniciarIMU()) {
    Serial.println("ERROR: no responde el sensor en 0x68. Revisa VCC, GND, SDA, SCL.");
    delay(1000);
  }
  cola = xStreamBufferCreate(COLA_BYTES, LOTE_BYTES);
  if (cola == NULL) cola = xStreamBufferCreate(8192, LOTE_BYTES);
#ifndef SOLO_USB
  iniciarEnlace();
  xTaskCreatePinnedToCore(tareaEnvio, "envio", 6144, NULL, 1, NULL, 0);
#endif
  Serial.printf("# firmware v6 reconexion (%s) | sensor WHO_AM_I=0x%02X (0x68=MPU6050, 0x70=MPU6500) | memoria libre %u\n",
                MODO_WIFI ? "wifi tcp" : "bluetooth spp", whoami, (unsigned)ESP.getFreeHeap());
  Serial.println("# n,t_ms,ax,ay,az,gx,gy,gz");

#if ESP_ARDUINO_VERSION_MAJOR >= 3
  timer = timerBegin(1000000);
  timerAttachInterrupt(timer, &onTimer);
  timerAlarm(timer, 1000000 / FS_HZ, true, 0);
#else
  timer = timerBegin(0, 80, true);
  timerAttachInterrupt(timer, &onTimer, true);
  timerAlarmWrite(timer, 1000000 / FS_HZ, true);
  timerAlarmEnable(timer);
#endif
}

//lectura a 100 Hz
void loop() {
  ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20));
  uint32_t tk = ticks;
  if (tk == ultimoTick) return;
  ultimoTick = tk;

  uint8_t b[14];
  Wire.beginTransmission(IMU_ADDR); Wire.write(0x3B); Wire.endTransmission(false);
  if (Wire.requestFrom((uint8_t)IMU_ADDR, (uint8_t)14) != 14) return;
  for (int i = 0; i < 14; i++) b[i] = Wire.read();
  int16_t r[7];
  for (int i = 0; i < 7; i++) r[i] = (int16_t)((b[2 * i] << 8) | b[2 * i + 1]);

  uint32_t t_ms = millis();
  char linea[120];
  int len = snprintf(linea, sizeof(linea), "%lu,%lu,%.4f,%.4f,%.4f,%.5f,%.5f,%.5f\n",
                     (unsigned long)tk, (unsigned long)t_ms,
                     r[0] / ACC_LSB * G, r[1] / ACC_LSB * G, r[2] / ACC_LSB * G,
                     r[4] / GYR_LSB * DEG2RAD, r[5] / GYR_LSB * DEG2RAD, r[6] / GYR_LSB * DEG2RAD);
  Serial.write((const uint8_t *)linea, len);

  //trama de 23 bytes
  static uint32_t descartadas = 0;
  if (hayCliente) {
    uint8_t fr[23];
    int16_t c6[6] = {r[0], r[1], r[2], r[4], r[5], r[6]};
    fr[0] = 0xAA; fr[1] = 0x55;
    memcpy(fr + 2, &tk, 4); memcpy(fr + 6, &t_ms, 4); memcpy(fr + 10, c6, 12);
    uint8_t suma = 0;
    for (int i = 2; i < 22; i++) suma += fr[i];
    fr[22] = suma;
    if (xStreamBufferSpacesAvailable(cola) >= sizeof(fr)) xStreamBufferSend(cola, fr, sizeof(fr), 0);
    else descartadas++;
  }
#ifdef SOLO_USB
  if (tk % 500 == 0) Serial.printf("# usb temp=%.1f\n", temperatureRead());
#else
  if (tk % 500 == 0) imprimirEstado(descartadas);
#endif
}
