"""Reset the ESP32 and capture the PulseLex benchmark printout."""
import serial, sys, time
out = sys.argv[1]
s = serial.Serial("/dev/ttyUSB0", 115200, timeout=1)
s.dtr = False; s.rts = True; time.sleep(0.1); s.rts = False
buf = ""; t0 = time.time()
while time.time() - t0 < 60 and "PULSELEX_END" not in buf:
    buf += s.read(4096).decode(errors="ignore")
buf = buf[buf.find("PULSELEX_BEGIN"):]; print(buf); open(out, "w").write(buf)
