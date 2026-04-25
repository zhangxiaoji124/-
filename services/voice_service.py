import threading
import wave

import pyaudio
import speech_recognition as sr


class VoiceRecorder:
    """语音录制器"""

    def __init__(self, sample_rate=16000, channels=1, chunk_size=1024):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.audio = pyaudio.PyAudio()
        self.is_recording = False
        self.frames = []
        self.stream = None

    def start_recording(self):
        self.is_recording = True
        self.frames = []
        self.stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size,
        )

        def record():
            while self.is_recording:
                try:
                    data = self.stream.read(self.chunk_size)
                    self.frames.append(data)
                except Exception as exc:
                    print(f"录音错误: {exc}")
                    break

        self.record_thread = threading.Thread(target=record)
        self.record_thread.start()

    def stop_recording(self):
        self.is_recording = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if hasattr(self, "record_thread"):
            self.record_thread.join()

    def save_audio(self, filename: str) -> str:
        if not filename.endswith(".wav"):
            filename += ".wav"
        wf = wave.open(filename, "wb")
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.audio.get_sample_size(pyaudio.paInt16))
        wf.setframerate(self.sample_rate)
        wf.writeframes(b"".join(self.frames))
        wf.close()
        return filename

    def cleanup(self):
        self.audio.terminate()


class SpeechRecognizer:
    """语音识别器"""

    def __init__(self, language="zh-CN"):
        self.recognizer = sr.Recognizer()
        self.language = language

    def recognize_audio_file(self, audio_file: str) -> str:
        try:
            with sr.AudioFile(audio_file) as source:
                audio_data = self.recognizer.record(source)
            return self.recognizer.recognize_google(audio_data, language=self.language)
        except (sr.UnknownValueError, sr.RequestError):
            return ""
