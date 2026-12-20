# Third-party code, models, and AI assistants

This project uses third-party software and model files that are downloaded by the notebook or runtime. Model weights are not included in this repository. Check the linked upstream terms before downloading or redistributing them.

| Component | Use | License / attribution |
|---|---|---|
| [Ditto](https://github.com/antgroup/ditto-talkinghead) | Talking-head rendering | Apache-2.0, per upstream repository |
| [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) | Optional cloned-voice TTS | Apache-2.0, per upstream repository/model card |
| [Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Camera-frame understanding and response generation | Apache-2.0, per model card |
| [MuseTalk](https://github.com/TMElyralab/MuseTalk) | Baseline lip-sync model | See upstream repository and model-weight terms |
| faster-whisper / Whisper | Speech recognition | See upstream code and model terms |
| MediaPipe Face Landmarker | Face cues | See upstream terms |
| Silero VAD and Smart Turn v3.2 | Speech endpointing and turn-taking | See upstream terms; Smart Turn is identified as BSD-2-Clause in the experiment notes |
| Kokoro-82M | Optional stock-voice TTS | See the model card; its stock voice is not a voice-cloning model |

## AI assistants

Claude and OpenAI Codex were used for research and coding assistance. The author ran the experiments and is responsible for reviewing the implementation, results, citations, and final submission.

## Repository license

No project-wide license has been selected yet. The repository's own code should not be assumed to be MIT or Apache-2.0 until the author chooses and adds a `LICENSE` file. Third-party licenses continue to apply to their respective components.
