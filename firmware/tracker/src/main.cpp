// 트래킹 암 펌웨어 (5축, 팔 끝에 카메라). 각도 계산은 PC(tracker/track_arm.py)가 하고, 아두이노는 받은 각도로 움직이기만 한다.
// 핀: 아래부터 1번=D5, 2번=D6, 3번=D9, 4번=D10, 5번=D11. 서보 전원은 외부, GND는 아두이노와 공유.
//
// 받는 명령 (115200bps, 한 줄씩)
//   A,a1,a2,a3,a4,a5   서보 5개의 목표 각도(0~180). 추적 중 PC가 초당 최대 20번 보낸다. 성공하면 답하지 않는다(시리얼이 넘치지 않게)
//   S1,120             서보 하나만 (각도 맞추기용)  응답: OK S1,120
//   V,40               서보 속도: 40ms마다 1도(초당 25도). 2~200  응답: OK V,40
//   STOP               그 자리에 정지  응답: OK STOP
//   ?                  현재 각도 출력
// 보내는 것: READY(켜졌을 때), ERR ...(형식이 틀렸을 때)
// 움직임: 새 목표가 오면 모든 서보가 '동시에 출발해 동시에 도착'하고, 출발·도착 때 천천히(가감속) 움직인다.
//   걸리는 시간 = 가장 많이 움직이는 서보의 각도 차 × stepMs (PC의 busy 계산과 같다).
//   각도는 소수점까지 계산해 마이크로초 펄스로 써서 1도 단위 계단이 없다.
// 통제 팔과 달리 명령이 끊겨도 그 자리에 멈춰 있는다. 카메라만 들고 있어 길을 막는 역할이 아니기 때문이다.
#include <Arduino.h>
#include <Servo.h>

const int SERVO_COUNT = 5;
const int PINS[SERVO_COUNT] = {5, 6, 9, 10, 11};
// 켜질 때(재시작 포함) 자세. PC의 대기 자세 --home 기본값과 같게 둔다
const int START_ANGLES[SERVO_COUNT] = {90, 90, 90, 60, 90};  // 4번 60(책상을 봄), 5번(카메라) 90 고정. yolo_track.py START와 같게
// 관절별 안전 범위(사용자가 실제 팔로 잰 값). 이 밖의 각도는 어떤 명령이 와도 범위 끝으로 잘라서 쓴다
//   2번 어깨 70~125: 70보다 숙이면 팔 끝 무게로 무너져 책상에 박는다. 3·4번은 45~135로 넓힘(시험 중)
const int SAFE_MIN[SERVO_COUNT] = {0, 70, 45, 45, 0};
const int SAFE_MAX[SERVO_COUNT] = {180, 125, 135, 135, 180};
// 서보 속도: 평균 stepMs마다 1도. 기본 5ms = 초당 약 200도. 분석할 때는 V,40(초당 25도)처럼 느리게
const unsigned long STEP_MS_DEFAULT = 5;
const unsigned long STEP_MS_MIN = 2, STEP_MS_MAX = 200;
unsigned long stepMs = STEP_MS_DEFAULT;
const int LINE_MAX = 40;

// Servo 라이브러리 기본 펄스 범위(0도=544us, 180도=2400us). write(각도)와 같은 위치가 되게 맞춘다
const float PULSE_MIN_US = 544.0, PULSE_MAX_US = 2400.0;
const unsigned long UPDATE_MS = 10;    // 위치를 다시 계산하는 간격 (서보 펄스 주기 20ms보다 촘촘하게)

Servo servos[SERVO_COUNT];
float position[SERVO_COUNT];           // 지금 위치(도, 소수점)
float moveFrom[SERVO_COUNT];           // 이번 이동의 출발 위치
int targetAngle[SERVO_COUNT];          // 이번 이동의 도착 각도(정수, 안전 범위 안)
unsigned long moveStart = 0, moveDuration = 0;   // ms
unsigned long lastUpdate = 0;
String lineBuffer;

void writeServo(int i, float angle) {
  float us = PULSE_MIN_US + angle * (PULSE_MAX_US - PULSE_MIN_US) / 180.0;
  servos[i].writeMicroseconds((int)(us + 0.5));
}

// startMove: targetAngle이 바뀐 뒤 부른다. 지금 위치에서 새로 출발하도록 이동 계획을 다시 세운다
void startMove() {
  float longest = 0;
  for (int i = 0; i < SERVO_COUNT; i++) {
    moveFrom[i] = position[i];
    float d = fabs(targetAngle[i] - position[i]);
    if (d > longest) longest = d;
  }
  moveStart = millis();
  moveDuration = (unsigned long)(longest * stepMs);
}

// ease: 0~1 진행률을 가감속 곡선으로 (smoothstep: 처음과 끝의 속도가 0이라 덜컥거리지 않는다)
float ease(float t) {
  return t * t * (3.0 - 2.0 * t);
}

// updateServos: UPDATE_MS마다 모든 서보 위치를 같은 진행률로 계산. delay를 쓰지 않아 움직이는 중에도 새 목표를 받는다
void updateServos() {
  if (millis() - lastUpdate < UPDATE_MS) return;
  lastUpdate = millis();
  float t = 1.0;
  if (moveDuration > 0) {
    t = (float)(millis() - moveStart) / (float)moveDuration;
    if (t > 1.0) t = 1.0;
  }
  float k = ease(t);
  for (int i = 0; i < SERVO_COUNT; i++) {
    float next = moveFrom[i] + (targetAngle[i] - moveFrom[i]) * k;
    if (fabs(next - position[i]) < 0.01) continue;
    position[i] = next;
    writeServo(i, position[i]);
  }
}

// A,a1,a2,a3,a4,a5 처리. 하나라도 틀리면 아무것도 바꾸지 않는다
bool handleAll(const String& line) {
  int values[SERVO_COUNT];
  int start = 2;
  for (int i = 0; i < SERVO_COUNT; i++) {
    int comma = line.indexOf(',', start);
    if (i < SERVO_COUNT - 1 && comma < 0) return false;
    String part = (comma < 0) ? line.substring(start) : line.substring(start, comma);
    part.trim();
    if (part.length() == 0) return false;
    values[i] = part.toInt();
    if (values[i] < 0 || values[i] > 180) return false;
    start = comma + 1;
  }
  bool changed = false;
  for (int i = 0; i < SERVO_COUNT; i++) {
    int safe = constrain(values[i], SAFE_MIN[i], SAFE_MAX[i]);
    if (safe != targetAngle[i]) changed = true;
    targetAngle[i] = safe;
  }
  if (changed) startMove();   // 같은 목표를 다시 보낸 것(유지 신호)이면 지금 이동을 끊지 않는다
  return true;
}

// S1,120 처리
bool handleOne(const String& line) {
  int comma = line.indexOf(',');
  if (comma < 2) return false;
  int number = line.substring(1, comma).toInt();
  String angleText = line.substring(comma + 1);
  angleText.trim();
  int angle = angleText.toInt();
  if (number < 1 || number > SERVO_COUNT || angleText.length() == 0 || angle < 0 || angle > 180) return false;
  int safe = constrain(angle, SAFE_MIN[number - 1], SAFE_MAX[number - 1]);
  targetAngle[number - 1] = safe;
  startMove();
  Serial.print("OK S"); Serial.print(number); Serial.print(","); Serial.print(safe);
  if (safe != angle) {      // 잘렸으면 알려 준다
    Serial.print(" (안전 범위 "); Serial.print(SAFE_MIN[number - 1]); Serial.print("~"); Serial.print(SAFE_MAX[number - 1]); Serial.print(")");
  }
  Serial.println();
  return true;
}

void printStatus() {
  Serial.print("STATUS angles=");
  for (int i = 0; i < SERVO_COUNT; i++) {
    Serial.print((int)(position[i] + 0.5));
    Serial.print(i < SERVO_COUNT - 1 ? "," : "\n");
  }
}

void handleLine(String line) {
  line.trim();
  if (line.length() == 0) return;
  char c = toupper(line[0]);
  if (c == 'A' && line.length() > 2 && line[1] == ',' && handleAll(line)) return;
  if (line.equalsIgnoreCase("STOP")) {
    for (int i = 0; i < SERVO_COUNT; i++) targetAngle[i] = (int)(position[i] + 0.5);
    startMove();
    Serial.println("OK STOP");
    return;
  }
  if (line == "?") { printStatus(); return; }
  if (c == 'V' && line.length() > 2 && line[1] == ',') {
    long ms = line.substring(2).toInt();
    if (ms >= (long)STEP_MS_MIN && ms <= (long)STEP_MS_MAX) {
      stepMs = (unsigned long)ms;
      Serial.print("OK V,"); Serial.println(stepMs);
      return;
    }
  }
  if (c == 'S' && handleOne(line)) return;
  Serial.println("ERR 명령: A,a1,a2,a3,a4,a5 / S1,120 / V,40 / STOP / ?");
}

// readSerial: 줄바꿈이 올 때까지 모았다가 처리 (\r\n, \n 둘 다)
void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      handleLine(lineBuffer);
      lineBuffer = "";
    } else if (lineBuffer.length() < LINE_MAX) {
      lineBuffer += c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < SERVO_COUNT; i++) {
    position[i] = START_ANGLES[i];
    moveFrom[i] = START_ANGLES[i];
    targetAngle[i] = START_ANGLES[i];
    servos[i].write(START_ANGLES[i]);
    servos[i].attach(PINS[i]);
    delay(300);                       // 하나씩 붙여 전류가 한꺼번에 몰리지 않게
  }
  Serial.println("READY");
}

void loop() {
  readSerial();
  updateServos();
}
