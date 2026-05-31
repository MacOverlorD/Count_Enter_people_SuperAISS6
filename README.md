# Door Entry Counter

ระบบนับจำนวนคนเข้าและออกผ่านประตูจากวิดีโอ โดยใช้ YOLO ตรวจจับคน,
ByteTrack ติดตามแต่ละบุคคลข้ามเฟรม และ state machine ตรวจสอบการข้ามเส้นประตู
ก่อนบันทึก event

## หลักการทำงาน

1. ตรวจจับเฉพาะวัตถุประเภท `person` ด้วย YOLO
2. ใช้ ByteTrack กำหนด `track_id` เพื่อติดตามคนเดิมข้ามหลายเฟรม
3. ใช้จุดกึ่งกลางด้านล่างของ bounding box เป็นตำแหน่งโดยประมาณของเท้า
4. ตรวจว่าตำแหน่งดังกล่าวข้าม `door_line` จากฝั่งนอกไปฝั่งใน หรือจากฝั่งในไปฝั่งนอก
5. ยืนยัน event เมื่อ track อยู่ฝั่งใหม่ตามเงื่อนไขใน config เพื่อลดการนับผิดจากการสั่นของกล้องหรือ track ที่แกว่งใกล้เส้น

ผลลัพธ์ที่รายงาน:

- `Number of people entering`: จำนวนคนเดินเข้า
- `Number of people exiting`: จำนวนคนเดินออก
- `Total door traffic`: จำนวนการเดินผ่านประตูรวม
- `Net people inside`: ผลต่าง `enter - exit`

## โครงสร้างไฟล์

```text
.
|-- people_entry_counter.py   # โปรแกรมหลัก
|-- calibrate_config.py       # เครื่องมือกำหนดเส้นประตูและจุดอ้างอิง
|-- config.json               # config ที่ปรับสำหรับวิดีโอ Demo
|-- config.example.json       # ตัวอย่าง config สำหรับนำไปใช้กับวิดีโออื่น
|-- entrance.mov              # วิดีโอ Demo
|-- requirements.txt          # Python dependencies
|-- yolov8n.pt                # โมเดลขนาดเล็ก รันเร็ว
|-- yolov8s.pt                # โมเดลที่ใช้สำหรับ Demo เพื่อเพิ่มความแม่นยำ
`-- outputs/
    |-- state_machine_count.mp4
    `-- state_machine_count.events.csv
```

## Requirements

- Python 3.10 ขึ้นไป
- Windows PowerShell หรือ terminal ที่รัน Python ได้
- พื้นที่ว่างเพียงพอสำหรับวิดีโอ output

## Setup

เปิด PowerShell แล้วเข้าไปยังโฟลเดอร์โปรเจกต์:

```powershell
cd "C:\Users\acer\Documents\Codex\2026-05-31\files-mentioned-by-the-user-entrance"
```

แนะนำให้สร้าง virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

ติดตั้ง dependencies:

```powershell
python -m pip install -r requirements.txt
```

หาก PowerShell ไม่อนุญาตให้ activate virtual environment สามารถรัน Python
ใน `.venv` โดยตรงได้:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run Demo

คำสั่งสำหรับรัน Demo ด้วย config และโมเดลที่ปรับไว้แล้ว:

```powershell
python people_entry_counter.py `
  --video ".\entrance.mov" `
  --config ".\config.json" `
  --model ".\yolov8s.pt" `
  --output ".\outputs\state_machine_count.mp4"
```

ถ้าไม่ได้ activate virtual environment ให้ใช้:

```powershell
.\.venv\Scripts\python.exe people_entry_counter.py `
  --video ".\entrance.mov" `
  --config ".\config.json" `
  --model ".\yolov8s.pt" `
  --output ".\outputs\state_machine_count.mp4"
```

เมื่อรันเสร็จ โปรแกรมจะแสดงผลสรุปใน terminal และสร้างไฟล์:

```text
outputs/state_machine_count.mp4
outputs/state_machine_count.events.csv
```

ไฟล์ CSV จะเก็บ event ที่นับได้แต่ละครั้ง เช่น frame, เวลา, track ID, ทิศทาง
และยอดสะสม

## Demo Result

ผลจากวิดีโอ Demo ชุดปัจจุบัน:

| รายการ | จำนวน |
| --- | ---: |
| จำนวนคนเข้าที่นับด้วยตา | 11 |
| จำนวนคนเข้าที่ระบบตรวจพบ | 10 |
| ความแม่นยำเบื้องต้นสำหรับขาเข้า | 90.9% |

หมายเหตุ: ค่า `Net people inside` อาจติดลบได้หากเริ่มถ่ายวิดีโอในขณะที่มีคน
อยู่ด้านในพื้นที่อยู่แล้ว จึงควรใช้จำนวนตั้งต้นหากต้องการวัด occupancy จริง

## ใช้กับวิดีโอใหม่

วิดีโอจากตำแหน่งกล้องใหม่ต้อง calibrate ก่อน เพราะตำแหน่งเส้นประตูและ
ฝั่งด้านในอาคารอาจเปลี่ยนไป:

```powershell
python calibrate_config.py `
  --video ".\entrance.mov" `
  --frame 300 `
  --output ".\config.json"
```

ในหน้าต่าง calibration ให้คลิก:

1. จุดเริ่มต้นของเส้นประตู
2. จุดสิ้นสุดของเส้นประตู
3. จุดที่อยู่ฝั่งด้านใน
4. จุดที่อยู่ฝั่งด้านนอก
5. จุดอ้างอิงบนวัตถุที่อยู่นิ่ง เช่น ขอบประตู ขอบผนัง หรือป้าย

กด `s` เพื่อบันทึก config แล้วจึงรันโปรแกรมหลักอีกครั้ง

## Config สำคัญ

ค่าที่ใช้กับ Demo ล่าสุดใน `config.json`:

```json
{
  "confidence": 0.35,
  "confirmation_frames": 2,
  "confirmation_distance": 10
}
```

- `confidence`: ค่าความมั่นใจขั้นต่ำของ YOLO หากลดต่ำเกินไป tracker อาจแกว่ง
- `confirmation_frames`: จำนวนเฟรมขั้นต่ำที่ track ต้องอยู่ฝั่งใหม่ก่อน confirm
- `confirmation_distance`: ระยะขั้นต่ำจากเส้นก่อน confirm event
- `door_roi_margin`: ความกว้างของพื้นที่ตรวจ crossing รอบเส้นประตู
- `event_cooldown_frames`: ระยะพักก่อนนับ event ถัดไปของ track เดิม

สำหรับ Demo นี้ควรใช้ค่าปัจจุบันก่อน เพราะผ่านการทดลองกับวิดีโอแล้ว

## ข้อจำกัด

- คนเดินชิดกันหรือบังกันอาจทำให้ tracker หลุดและเกิด missed detection
- ตำแหน่งกล้องที่เปลี่ยนไปต้อง calibrate ใหม่
- การลด confidence ไม่ได้ทำให้ผลดีขึ้นเสมอไป เพราะอาจเพิ่ม false detection
- หากต้องการใช้งานจริง ควรทดสอบกับหลายวิดีโอและเทียบกับการนับด้วยตา