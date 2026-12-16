// ② 교차로 통제 팔 펌웨어 (팔 2대 공통). 팔 하나가 도로 2개(도로1, 도로2)를 밑판을 돌려 번갈아 막는다.
//   N팔: 도로1=북, 도로2=서 / E팔: 도로1=남, 도로2=동  (어느 도로가 어느 쪽인지는 브리지의 arms.json이 정한다)
// 핀: 1번=D5(밑판), 2번=D6(어깨), 3번=D9(팔꿈치), 4번=D10(손목). 서보 전원은 외부(AA 4개), GND는 아두이노와 공유.
// 두 팔 모두 같은 펌웨어를 쓴다.
//
// 자세(글자 하나 + 줄바꿈으로 받는다)
//   A  도로1 일자: 2차선 모두 막음        B  도로1 절반: 들어오는 차선만 막음
//   C  도로2 일자: 2차선 모두 막음        D  도로2 절반: 들어오는 차선만 막음
//   U  들어 올림: 두 도로 모두 열림
// 받는 명령 (9600bps, 한 줄씩)
//   A/B/C/D/U            자세 바꾸기. 응답: OK B (바뀔 때만)
//   P,B,a1,a2,a3,a4      자세의 각도 저장(브리지가 시작할 때 arms.json 값을 보낸다)  응답: OK P,B
//   S1,120               각도 맞추기용 수동 명령. 수동 모드에서는 하트비트를 쓰지 않는다  응답: OK S1,120
//   STOP                 그 자리에 정지(수동 모드)  응답: OK STOP
//   ?                    현재 상태 출력
// 보내는 것
//   READY                켜졌을 때
//   TIMEOUT A            자세 명령이 2초 넘게 안 오면 지금 막고 있는 도로를 일자(A 또는 C)로 막은 뒤 알림
#include <Arduino.h>
#include <Servo.h>

const int SERVO_COUNT = 4;
const int PINS[SERVO_COUNT] = {5, 6, 9, 10};
const int START_ANGLE = 90;
const unsigned long STEP_MS = 30;             // 1도 움직이는 간격(ms). 클수록 느림. 30 = 초당 약 33도, 90도에 2.7초
const unsigned long HEARTBEAT_MS = 2000;      // 이 시간 동안 자세 명령이 없으면 일자로 막는다

// 자세 번호. 각도 기본값은 모두 90(움직이지 않음). 실제 값은 브리지가 P 명령으로 보낸다
enum Pose { POSE_A = 0, POSE_B, POSE_C, POSE_D, POSE_U, POSE_COUNT };
const char POSE_CHARS[POSE_COUNT] = {'A', 'B', 'C', 'D', 'U'};
// 명령이 끊겼을 때 갈 자세: 절반(B, D)은 같은 도로의 일자로, 들어 올림(U)은 도로1 일자로
const int FAILSAFE_POSE[POSE_COUNT] = {POSE_A, POSE_A, POSE_C, POSE_C, POSE_A};
int presets[POSE_COUNT][SERVO_COUNT] = {
  {90, 90, 90, 90},
  {90, 90, 90, 90},
  {90, 90, 90, 90},
  {90, 90, 90, 90},
  {90, 90, 90, 90},
};

Servo servos[SERVO_COUNT];
int currentAngle[SERVO_COUNT];
int targetAngle[SERVO_COUNT];
unsigned long lastStep = 0;
String lineBuffer;

bool poseMode = false;          // true: 자세 명령으로 움직이는 중(하트비트 감시). false: 수동(S, STOP)
int currentPose = POSE_A;
unsigned long lastPoseMs = 0;

void applyPose(int pose) {
  for (int i = 0; i < SERVO_COUNT; i++) targetAngle[i] = presets[pose][i];
}

// stepServos: 목표와 다른 서보를 1도씩 이동. delay로 기다리지 않아 움직이는 중에도 명령을 받는다
void stepServos() {
  if (millis() - lastStep < STEP_MS) return;
  lastStep = millis();
  for (int i = 0; i < SERVO_COUNT; i++) {
    if (currentAngle[i] == targetAngle[i]) continue;
    currentAngle[i] += (currentAngle[i] < targetAngle[i]) ? 1 : -1;
    servos[i].write(currentAngle[i]);
  }
}

int poseIndex(char c) {
  for (int i = 0; i < POSE_COUNT; i++) if (c == POSE_CHARS[i]) return i;
  return -1;
}

// P,B,a1,a2,a3,a4 처리. 성공하면 true
bool handlePreset(const String& line) {
  if (line.length() < 4 || line[1] != ',') return false;
  int pose = poseIndex(toupper(line[2]));
  if (pose < 0 || line[3] != ',') return false;
  int values[SERVO_COUNT];
  int start = 4;
  for (int i = 0; i < SERVO_COUNT; i++) {
    int comma = line.indexOf(',', start);
    String part = (comma < 0) ? line.substring(start) : line.substring(start, comma);
    part.trim();
    if (part.length() == 0) return false;
    values[i] = part.toInt();
    if (values[i] < 0 || values[i] > 180) return false;
    if (i < SERVO_COUNT - 1 && comma < 0) return false;
    start = comma + 1;
  }
  for (int i = 0; i < SERVO_COUNT; i++) presets[pose][i] = values[i];
  if (poseMode && currentPose == pose) applyPose(pose);   // 지금 자세의 각도를 바꿨으면 바로 반영
  Serial.print("OK P,"); Serial.println(POSE_CHARS[pose]);
  return true;
}

// S1,120 처리 (uno_t와 같은 형식)
bool handleManual(const String& line) {
  int comma = line.indexOf(',');
  if (comma < 2) return false;
  int number = line.substring(1, comma).toInt();
  String angleText = line.substring(comma + 1);
  angleText.trim();
  int angle = angleText.toInt();
  if (number < 1 || number > SERVO_COUNT || angleText.length() == 0 || angle < 0 || angle > 180) return false;
  poseMode = false;
  targetAngle[number - 1] = angle;
  Serial.print("OK S"); Serial.print(number); Serial.print(","); Serial.println(angle);
  return true;
}

void printStatus() {
  Serial.print("STATUS mode="); Serial.print(poseMode ? "pose" : "manual");
  Serial.print(" pose="); Serial.print(POSE_CHARS[currentPose]);
  Serial.print(" angles=");
  for (int i = 0; i < SERVO_COUNT; i++) { Serial.print(currentAngle[i]); Serial.print(i < SERVO_COUNT - 1 ? "," : "\n"); }
}

void handleLine(String line) {
  line.trim();
  if (line.length() == 0) return;
  char c = toupper(line[0]);

  if (line.length() == 1 && poseIndex(c) >= 0) {
    int pose = poseIndex(c);
    lastPoseMs = millis();
    if (!poseMode || pose != currentPose) {
      poseMode = true;
      currentPose = pose;
      applyPose(pose);
      Serial.print("OK "); Serial.println(c);
    }
    return;
  }
  if (line.equalsIgnoreCase("STOP")) {
    poseMode = false;
    for (int i = 0; i < SERVO_COUNT; i++) targetAngle[i] = currentAngle[i];
    Serial.println("OK STOP");
    return;
  }
  if (line == "?") { printStatus(); return; }
  if (c == 'P' && handlePreset(line)) return;
  if (c == 'S' && handleManual(line)) return;
  Serial.println("ERR 명령: A/B/C/D/U, P,B,a1,a2,a3,a4, S1,120, STOP, ?");
}

// readSerial: 들어온 글자를 모았다가 줄바꿈이 오면 처리 (\r\n, \n 둘 다)
void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      handleLine(lineBuffer);
      lineBuffer = "";
    } else if (lineBuffer.length() < 40) {
      lineBuffer += c;
    }
  }
}

// 명령이 끊기면(브리지·네트워크·두뇌 문제) 길을 열어 둔 채로 남지 않게 지금 도로를 일자로 막는다
void checkHeartbeat() {
  if (!poseMode) return;
  int safe = FAILSAFE_POSE[currentPose];
  if (safe == currentPose) return;
  if (millis() - lastPoseMs > HEARTBEAT_MS) {
    currentPose = safe;
    applyPose(safe);
    Serial.print("TIMEOUT "); Serial.println(POSE_CHARS[safe]);
  }
}

void setup() {
  Serial.begin(9600);
  for (int i = 0; i < SERVO_COUNT; i++) {
    currentAngle[i] = START_ANGLE;
    targetAngle[i] = START_ANGLE;
    servos[i].write(START_ANGLE);
    servos[i].attach(PINS[i]);
    delay(300);                              // 하나씩 붙여 전류가 한꺼번에 몰리지 않게
  }
  Serial.println("READY");
}

void loop() {
  readSerial();
  checkHeartbeat();
  stepServos();
}
