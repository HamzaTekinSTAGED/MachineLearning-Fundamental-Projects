import queue
import sounddevice as sd
import json
import requests
from vosk import Model, KaldiRecognizer

# -------- CONFIG --------
ARDUINO_IP = "10.32.1.220"   # Arduino IP
MODEL_PATH = "vosk-model"

q = queue.Queue()

# -------- AUDIO CALLBACK --------
def callback(indata, frames, time, status):
    if status:
        print(status)
    q.put(bytes(indata))

# -------- SEND COMMAND --------
def send_command(cmd):
    try:
        if cmd == "on":
            requests.get(f"http://{ARDUINO_IP}/on")
            print("LED ON gönderildi")

        elif cmd == "off":
            requests.get(f"http://{ARDUINO_IP}/off")
            print("LED OFF gönderildi")

    except Exception as e:
        print("WiFi hatası:", e)

# -------- MAIN --------
def main():
    print("Model yükleniyor...")
    model = Model(MODEL_PATH)

    recognizer = KaldiRecognizer(model, 16000)

    print("Dinleniyor... (on / off söyle)")

    with sd.RawInputStream(
        samplerate=16000,
        blocksize=8000,
        dtype='int16',
        channels=1,
        callback=callback
    ):
        while True:
            data = q.get()

            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                text = result.get("text", "")

                if text:
                    print("Algılanan:", text)

                    # --- COMMAND MAPPING ---
                    if "on" in text:
                        send_command("on")

                    elif "off" in text:
                        send_command("off")

            else:
                partial = json.loads(recognizer.PartialResult())
                # realtime görmek istersen aç:
                # print(partial.get("partial", ""))


if __name__ == "__main__":
    main()
