import gradio as gr
import pandas as pd
import os
import threading
from time import sleep

from pipeline import SERPipeline

class SERInterface:
    def __init__(self):
        # We delay pipeline initialization until UI creates it, or load it instantly. 
        # For memory reasons, creating it on first run or globally is fine.
        self.pipeline = None
        self.logs = []
        self.is_processing = False

    def get_pipeline(self):
        if self.pipeline is None:
            self.logs.append("Initializing ML Models on GPU... Please wait.")
            self.pipeline = SERPipeline("dataset")
        return self.pipeline

    def logger(self, msg):
        self.logs.append(msg)
        # keep last 50 logs
        self.logs = self.logs[-50:]

    def process_inputs(self, urls_text, file_obj, sample_rate_str, progress=gr.Progress()):
        if self.is_processing:
            return "Already processing!", "\n".join(self.logs)

        self.is_processing = True
        self.logs.clear()
        
        sr_map = {"16kHz": 16000, "24kHz": 24000}
        sample_rate = sr_map.get(sample_rate_str, 16000)

        urls = []
        if urls_text:
            urls.extend([u.strip() for u in urls_text.split("\n") if u.strip()])
        
        if file_obj is not None:
            with open(file_obj.name, 'r') as f:
                urls.extend([line.strip() for line in f if line.strip()])

        # remove duplicates
        urls = list(set(urls))

        if not urls:
            self.is_processing = False
            return "No URLs provided.", "\n".join(self.logs)

        pipeline = self.get_pipeline()
        
        for i, url in enumerate(urls):
            self.logger(f"Start [Video {i+1}/{len(urls)}]: {url}")
            progress((i, len(urls)), desc=f"Video {i+1}/{len(urls)}")
            pipeline.process_url(url, sample_rate, progress_cb=progress, log_cb=self.logger)

        self.logger("All URL processing complete!")
        self.is_processing = False
        return "Finished processing.", "\n".join(self.logs)

    def load_dataset(self):
        csv_path = "dataset/metadata.csv"
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            return df
        return pd.DataFrame()

    def get_audio_path(self, idx, df):
        if idx is not None and len(df) > idx:
            rel_path = df.iloc[idx]['file_path']
            return f"dataset/{rel_path}"
        return None

    def create_ui(self):
        with gr.Blocks(theme=gr.themes.Soft()) as demo:
            gr.Markdown("# 🎭 Speech Emotion Recognition Dataset Creator")
            
            with gr.Tabs():
                # --- TAB 1: Input ---
                with gr.TabItem("1. Input"):
                    gr.Markdown("### Create High-Quality Audio Clips from YouTube")
                    gr.Markdown("GPU acceleration is heavily utilized. Audio passes through VAD, Noise reduction, Whisper transcription, and Emotion Confidence gating.")
                    with gr.Row():
                        with gr.Column():
                            urls_input = gr.Textbox(label="YouTube URLs (one per line)", lines=5)
                            file_upload = gr.File(label="Or upload .txt with URLs")
                        with gr.Column():
                            sample_rate_dropdown = gr.Dropdown(["16kHz", "24kHz"], value="16kHz", label="Sampling Rate")
                            start_btn = gr.Button("🚀 Start Processing", variant="primary")
                            status_out = gr.Textbox(label="Status")
                            
                # --- TAB 2: Monitor ---
                with gr.TabItem("2. Processing Monitor"):
                    log_console = gr.Textbox(label="System Logs", lines=15, interactive=False)
                    
                    # Periodic polling for logs
                    def fetch_logs():
                        return "\n".join(self.logs)
                        
                    refresh_btn = gr.Button("Refresh Logs")
                    refresh_btn.click(fetch_logs, outputs=log_console)

                # --- TAB 3: Dataset Explorer ---
                with gr.TabItem("3. Dataset Explorer"):
                    load_btn = gr.Button("Load / Refresh Dataset")
                    dataset_df = gr.Dataframe(interactive=False)
                    audio_player = gr.Audio(label="Preview Audio", interactive=False)
                    
                    def select_row(evt: gr.SelectData, df):
                        row_idx = evt.index[0] # Row index
                        path = self.get_audio_path(row_idx, df)
                        return path
                        
                    dataset_df.select(select_row, inputs=[dataset_df], outputs=[audio_player])
                    load_btn.click(self.load_dataset, outputs=dataset_df)

                # --- TAB 4: Stats Dashboard ---
                with gr.TabItem("4. Stats Dashboard"):
                    refresh_stats_btn = gr.Button("Refresh Statistics")
                    with gr.Row():
                        emotion_plot = gr.BarPlot(x="emotion_label", y="count", title="Emotion Distribution")
                        duration_plot = gr.BarPlot(x="duration_bin", y="count", title="Clip Duration Distribution")
                    
                    def gen_stats():
                        df = self.load_dataset()
                        if len(df) == 0:
                            return None, None
                        
                        emo_dist = df['emotion_label'].value_counts().reset_index()
                        emo_dist.columns = ['emotion_label', 'count']
                        
                        # Bin durations
                        df['duration_bin'] = pd.cut(df['duration'], bins=[0, 2.5, 3.5, 4.5, 5.0, 10.0], labels=["<2.5s", "2.5s-3.5s", "3.5s-4.5s", "4.5s-5.0s", ">5.0s"])
                        dur_dist = df['duration_bin'].value_counts().reset_index()
                        dur_dist.columns = ['duration_bin', 'count']
                        dur_dist['duration_bin'] = dur_dist['duration_bin'].astype(str)

                        return emo_dist, dur_dist

                    refresh_stats_btn.click(gen_stats, outputs=[emotion_plot, duration_plot])

            # Hook up events
            start_btn.click(
                fn=self.process_inputs,
                inputs=[urls_input, file_upload, sample_rate_dropdown],
                outputs=[status_out, log_console]
            )

        return demo

def launch_ui():
    app = SERInterface()
    demo = app.create_ui()
    demo.launch()
