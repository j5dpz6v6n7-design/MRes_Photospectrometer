/*
  ARDUINO + AS7343 Spectrophotometer measurement protocol

  Board: Arduino Nano 33 BLE Sense Rev2
  Sensor: AS7343
  Library: Adafruit_AS7343

  External LED: D2
  Sensor: I2C

  CYCLE:
  1. LED ON for 1 seconds
  2. Measurement after 0.5 seconds
  3. LED OFF for 1 seconds
  4. Measurement after 0.5 seconds
  5. Repeat

  Sensor settings:
  Gain: 4x
  ATIME: 99
  ASTEP: 999

  Serial Monitor: 115200 baud
*/

#include <Wire.h>
#include "Adafruit_AS7343.h"

#define LED_PIN 2

Adafruit_AS7343 as7343;

uint16_t readings[18];

const unsigned long STATE_DURATION = 1000;
const unsigned long MEASUREMENT_DELAY = 500;


// =====================================
// LED CONTROL
// =====================================

void LED_ON() {
  digitalWrite(LED_PIN, HIGH);
  Serial.println("[LED] ON");
}

void LED_OFF() {
  digitalWrite(LED_PIN, LOW);
  Serial.println("[LED] OFF");
}


// =====================================
// SENSOR MEASUREMENT
// =====================================

void takeMeasurement() {

  Serial.println();
  Serial.println("[SENSOR] Starting measurement...");

  Serial.println("[SENSOR] Calling readAllChannels()...");

  bool success = as7343.readAllChannels(readings);

  Serial.println("[SENSOR] Returned from readAllChannels()!");

  if (!success) {
    Serial.println("[ERROR] Measurement failed!");
    return;
  }

  Serial.println("[OK] Measurement successful!");

  const char* channelNames[] = {
    "F1", "F2", "F3", "F4",
    "F5", "F6", "F7", "F8",
    "CLEAR", "NIR", "DARK", "FLICKER",
    "VIS", "WIDE", "CHANNEL 14", "CHANNEL 15",
    "CHANNEL 16", "CHANNEL 17"
  };

  for (int i = 0; i < 18; i++) {
    Serial.print(channelNames[i]);
    Serial.print(": ");
    Serial.println(readings[i]);
  }

  Serial.println("--------------------------");
}


// =====================================
// SETUP
// =====================================

void setup() {

  Serial.begin(115200);
  delay(2000);

  Serial.println();
  Serial.println("================================");
  Serial.println(" AS7343 TEST PROGRAMME");
  Serial.println("================================");

  // Initialise external LED
  pinMode(LED_PIN, OUTPUT);
  LED_OFF();

  Serial.println("[OK] LED initialised");

  // Initialise I2C
  Wire.begin();

  // Set I2C timeout (milliseconds)
  Wire.setTimeout(1000);

  Serial.println("[INFO] Initialising AS7343...");

  if (!as7343.begin()) {

    Serial.println("[ERROR] AS7343 NOT DETECTED!");

    while (true) {
      LED_OFF();
      delay(1000);
    }
  }

  Serial.println("[OK] AS7343 detected!");

  // Configure sensor
  Serial.println("[INFO] Configuring sensor...");

  as7343.setGain(AS7343_GAIN_4X);
  as7343.setATIME(99);
  as7343.setASTEP(999);

  Serial.println("[OK] Sensor configured");
  Serial.println("[INFO] Gain: 2048x");

  Serial.print("[INFO] Integration time: ");
  Serial.print(as7343.getIntegrationTime());
  Serial.println(" ms");

  Serial.println("[INFO] Starting cycle...");
}


// =====================================
// MAIN LOOP
// =====================================

void loop() {

  unsigned long cycleStart;

  // -----------------------------------
  // LED ON PERIOD
  // -----------------------------------

  Serial.println();
  Serial.println("================================");
  Serial.println("[CYCLE] LED ON PERIOD");

  cycleStart = millis();

  LED_ON();

  Serial.println("[INFO] Waiting 0.5 seconds...");
  delay(MEASUREMENT_DELAY);

  Serial.println("[INFO] Taking LED ON measurement...");

  takeMeasurement();

  // Ensure LED remains ON for 1 second total
  unsigned long elapsed = millis() - cycleStart;

  if (elapsed < STATE_DURATION) {
    delay(STATE_DURATION - elapsed);
  }

  // ALWAYS switch LED off after ON period
  LED_OFF();


  // -----------------------------------
  // LED OFF PERIOD
  // -----------------------------------

  Serial.println();
  Serial.println("[CYCLE] LED OFF PERIOD");

  cycleStart = millis();

  // Explicitly ensure LED is off
  LED_OFF();

  Serial.println("[INFO] Waiting 0.5 second...");
  delay(MEASUREMENT_DELAY);

  Serial.println("[INFO] Taking LED OFF measurement...");

  takeMeasurement();

  // Ensure LED remains OFF for 1 second total
  elapsed = millis() - cycleStart;

  if (elapsed < STATE_DURATION) {
    delay(STATE_DURATION - elapsed);
  }

  LED_OFF();

  Serial.println("[INFO] Cycle complete");
}