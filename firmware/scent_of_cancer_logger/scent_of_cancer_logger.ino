/*
  Scent of Cancer - reference logger firmware (ESP32 + 2x ADS1115 + BME280)

  *** NOT TESTED ON HARDWARE. Treat as a starting point; verify every pin, address and voltage. ***

  Emits one ASCII line per sample at SAMPLE_HZ (see scripts/collect_data.py / mq/collection.py):
    DATA,<millis>,<MQ2>,<MQ3>,<MQ5>,<MQ7>,<MQ8>,<MQ9>,<MQ135>,<T_C>,<RH_pct>,<P_Pa>
  Values MQ* are raw 16-bit ADS1115 counts (single-ended, gain 1 => +-4.096 V full scale).

  Wiring assumptions (CHANGE TO MATCH YOUR BUILD):
    ADS1115 #1 addr 0x48: A0=MQ2 A1=MQ3 A2=MQ5 A3=MQ7
    ADS1115 #2 addr 0x49: A0=MQ8 A1=MQ9 A2=MQ135
    BME280 addr 0x76 (I2C) mounted INSIDE the sample chamber
  IMPORTANT: MQ module AO can reach 5 V, but ADS1115 inputs must stay <= VDD+0.3 V and gain 1 clips at 4.096 V.
  Use a divider or choose RL so Vout stays < 4 V, and record RL in configs/mq_array.yaml.
  MQ-7/MQ-9 are run at CONSTANT heater voltage here (heater cycling not supported by the Python pipeline).
*/
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include <Adafruit_BME280.h>

Adafruit_ADS1115 adsA, adsB;
Adafruit_BME280 bme;
const float SAMPLE_HZ = 1.0;
unsigned long nextTick = 0;

void setup() {
  Serial.begin(115200);
  Wire.begin();
  adsA.begin(0x48); adsB.begin(0x49);
  adsA.setGain(GAIN_ONE); adsB.setGain(GAIN_ONE);
  adsA.setDataRate(RATE_ADS1115_128SPS); adsB.setDataRate(RATE_ADS1115_128SPS);
  if (!bme.begin(0x76)) Serial.println("#META,error=bme280_not_found");
  Serial.println("#META,fw=scent_of_cancer_logger_0.1,sample_hz=1");
  nextTick = millis();
}

void loop() {
  if ((long)(millis() - nextTick) < 0) return;
  nextTick += (unsigned long)(1000.0 / SAMPLE_HZ);
  int16_t a0 = adsA.readADC_SingleEnded(0), a1 = adsA.readADC_SingleEnded(1);
  int16_t a2 = adsA.readADC_SingleEnded(2), a3 = adsA.readADC_SingleEnded(3);
  int16_t b0 = adsB.readADC_SingleEnded(0), b1 = adsB.readADC_SingleEnded(1), b2 = adsB.readADC_SingleEnded(2);
  Serial.printf("DATA,%lu,%d,%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.0f\n", millis(), a0, a1, a2, a3, b0, b1, b2,
                bme.readTemperature(), bme.readHumidity(), bme.readPressure());
}
