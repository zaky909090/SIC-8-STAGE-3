#include <Arduino.h>

// Tunanetra 1-LED actuator (freeze hardware: 1x LED hijau + 220R)
// Wiring: D18 --[220R]--> kaki panjang LED (kabel putih), kaki pendek --> GND (kabel abu).
// Protokol Serial 115200: A/1 = 1 kedip, B/2 = 2 kedip, C/3 = 3 kedip,
// D/4 = 4 kedip, E/5 = 5 kedip, OFF/0 = mati.
// Pola kedip agar 3 kelas tetap terbukti fisik dengan 1 LED.

#define LED 18

void blinkN(int n) {
  for (int i = 0; i < n; i++) {
    digitalWrite(LED, HIGH);
    delay(180);
    digitalWrite(LED, LOW);
    delay(180);
  }
}

void show(char label) {
  if (label == 'A') blinkN(1);
  else if (label == 'B') blinkN(2);
  else if (label == 'C') blinkN(3);
  else if (label == 'D') blinkN(4);
  else if (label == 'E') blinkN(5);
  Serial.print("LED ");
  Serial.print(label);
  Serial.println(" OK");
}

void setup() {
  Serial.begin(115200);
  pinMode(LED, OUTPUT);
  digitalWrite(LED, LOW);
  delay(400);
  Serial.println();
  Serial.println("TUNANETRA 1-LED ACTUATOR READY (D18)");
  Serial.println("Kirim A/B/C via Serial (model BISINDO -> kedip LED).");
  // self-test: pola A, B, C berurutan biar terlihat di video
  show('A'); delay(400);
  show('B'); delay(400);
  show('C'); delay(400);
}

void loop() {
  if (Serial.available()) {
    String s = Serial.readStringUntil('\n');
    s.trim();
    s.toUpperCase();
    if (s.length() == 0) return;
    char c = s.charAt(0);
    if (c == 'A' || c == '1') show('A');
    else if (c == 'B' || c == '2') show('B');
    else if (c == 'C' || c == '3') show('C');
    else if (c == 'D' || c == '4') show('D');
    else if (c == 'E' || c == '5') show('E');
    else if (s == "OFF" || s == "0") {
      digitalWrite(LED, LOW);
      Serial.println("LED OFF");
    } else {
      Serial.print("UNKNOWN:");
      Serial.println(s);
    }
  }
}
