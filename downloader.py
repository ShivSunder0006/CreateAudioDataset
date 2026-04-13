import os
import yt_dlp
import uuid
from typing import Optional

class Downloader:
    def __init__(self, output_dir: str = "temp_audio"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def download_audio(self, url: str) -> Optional[str]:
        """
        Downloads audio from a YouTube URL and saves it as a WAV file.
        Returns the path to the downloaded file.
        """
        temp_id = str(uuid.uuid4())
        out_template = os.path.join(self.output_dir, f"{temp_id}.%(ext)s")
        
        ydl_opts = {
            'format': 'bestaudio/best',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
                'preferredquality': '192',
            }],
            'outtmpl': out_template,
            'quiet': True,
            'cookiesfrombrowser': ('edge',), # Bypass YouTube bot detection using Brave
            'no_warnings': True,
            'ignoreerrors': True
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                if not info:
                    print(f"Failed to fetch info for {url}")
                    return None
            
            # The postprocessor changes the extension to .wav
            wav_path = os.path.join(self.output_dir, f"{temp_id}.wav")
            if os.path.exists(wav_path):
                return wav_path
            return None
            
        except Exception as e:
            print(f"Error downloading {url}: {e}")
            return None
