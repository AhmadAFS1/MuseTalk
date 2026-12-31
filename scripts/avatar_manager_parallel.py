import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import uuid
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.utils import load_all_model, VAE, PositionalEncoding
from musetalk.utils.audio_processor import AudioProcessor
from transformers import WhisperModel
from scripts.api_avatar import APIAvatar  # ✅ Use new API-friendly class
from scripts.concurrent_gpu_manager import GPUMemoryManager
from scripts.avatar_cache import AvatarCache
from scripts.avatar_s3_store import AvatarS3Store
from scripts.trt_runtime import load_unet_trt_backend, load_vae_trt_decoder


def _process_age_seconds():
    """Seconds since this process started (Linux /proc), or None."""
    try:
        start_ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        return uptime - start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


class _StartupClock:
    """Prints one line per startup step: its duration and the process age, so a
    fresh worker's log shows where server start-to-health time goes."""

    def __init__(self):
        self.last = time.monotonic()

    def __call__(self, label):
        now = time.monotonic()
        age = _process_age_seconds()
        suffix = f" (process +{age:.1f}s)" if age is not None else ""
        print(f"⏱️  startup {label}: {now - self.last:.1f}s{suffix}", flush=True)
        self.last = now


class ParallelAvatarManager:
    """
    Supports concurrent inference on single GPU with:
    - Memory budgeting for parallel requests
    - Smart avatar caching with TTL-based eviction
    - Thread-safe operations
    """
    
    def __init__(self, args, max_concurrent_inferences=3):
        self.args = args
        self.device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
        self.models_compiled = False
        self.unet_compiled = False
        self.vae_compiled = False
        self.unet_dtype = torch.float16
        self.vae_dtype = torch.float16
        self.eager_unet_model = None
        self.eager_vae_model = None
        self.unet_backend = None
        self.unet_backend_name = "pytorch"
        
        max_live_generations = max(1, int(os.getenv("LIVE_MAX_CONCURRENT_GENERATIONS", "1")))

        # GPU memory manager
        self.gpu_memory = GPUMemoryManager(
            gpu_id=getattr(args, "gpu_id", 0),
            max_live_generations=max_live_generations,
        )
        
        # Smart avatar cache
        self.avatar_cache = AvatarCache(
            max_cached_avatars=self._env_int("AVATAR_CACHE_MAX_AVATARS", 0),
            ttl_seconds=self._env_int("AVATAR_CACHE_TTL_SECONDS", 3600),
            max_memory_mb=self._env_float("AVATAR_CACHE_MAX_MEMORY_MB", 6000),
            cleanup_interval=60
        )
        
        # Thread pools
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent_inferences)
        self.avatar_warm_executor = ThreadPoolExecutor(
            max_workers=max(1, self._env_int("AVATAR_WARMUP_WORKERS", 8)),
            thread_name_prefix="avatar-warm",
        )
        
        # Request tracking
        self.active_requests = {}
        self.request_lock = threading.Lock()
        self.avatar_warmups = {}
        self.avatar_warmups_lock = threading.Lock()
        self.avatar_load_locks = {}
        self.avatar_load_locks_lock = threading.Lock()
        self.avatar_restore_failed_at = {}
        self.avatar_restore_results = {}
        self.avatar_restore_lock = threading.Lock()
        self.avatar_restore_retry_seconds = self._env_float("AVATAR_S3_RESTORE_RETRY_SECONDS", 60.0)
        self.avatar_s3_store = AvatarS3Store.from_env(version=self.args.version)
        
        # Load models ONCE
        self._init_models()
        
        # Model access lock
        self.model_lock = threading.Lock()
        
        # Start cache cleanup
        self.avatar_cache.start_cleanup()

    @staticmethod
    def _env_int(name, default):
        try:
            return int(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            return int(default)

    @staticmethod
    def _env_float(name, default):
        try:
            return float(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _parse_batch_size_list(raw):
        values = []
        seen = set()
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                value = max(1, int(token))
            except ValueError:
                continue
            if value in seen:
                continue
            values.append(value)
            seen.add(value)
        values.sort()
        return values

    @classmethod
    def _default_compile_shape_batches(cls):
        override = os.getenv("HLS_SCHEDULER_FIXED_BATCH_SIZES", "").strip()
        if override:
            parsed = cls._parse_batch_size_list(override)
            if parsed:
                return parsed

        values = [4, 8, 16, 32]
        try:
            max_batch = max(32, int(os.getenv("HLS_SCHEDULER_MAX_BATCH", "32")))
        except (TypeError, ValueError):
            max_batch = 32

        if max_batch > 32:
            rounded_upper = ((max_batch + 15) // 16) * 16
            next_size = 48
            while next_size <= rounded_upper:
                values.append(next_size)
                next_size += 16
        return values
    
    def _init_models(self):
        """Load models once"""
        print("🔧 Loading models...")
        mark = self._startup_mark = _StartupClock()
        mark("imports")

        self.skip_eager_unet = self._skip_eager_unet_requested()
        if self.skip_eager_unet:
            # Strict r5 serving only: the checked TensorRT stagewise engines replace the
            # eager UNet immediately and fallback is forbidden, so its 3.4 GB checkpoint
            # is neither downloaded nor loaded. The SD-VAE (avatar preparation) stays.
            # Ported from musetalk-r5-execution (default-off there).
            with open(self.args.unet_config, "r") as handle:
                config = json.load(handle)
            if not isinstance(config, dict) or any(
                type(config.get(key)) is not int or config[key] != value
                for key, value in (("in_channels", 8), ("out_channels", 4), ("cross_attention_dim", 384))
            ):
                raise RuntimeError("Skipping the eager UNet requires the canonical MuseTalk UNet interface")
            self.vae = VAE(model_path=os.path.join("models", self.args.vae_type))
            self.pe = PositionalEncoding(d_model=384)
            self.unet = SimpleNamespace(model=None, pe=PositionalEncoding(d_model=384), device=self.device)
        else:
            self.vae, self.unet, self.pe = load_all_model(
                unet_model_path=self.args.unet_model_path,
                vae_type=self.args.vae_type,
                unet_config=self.args.unet_config,
                device=self.device
            )
        mark("load_all_model" + (" (eager UNet skipped)" if self.skip_eager_unet else ""))

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

        self.pe = self.pe.half().to(self.device).eval()
        self.pe.requires_grad_(False)
        self.vae.vae = self.vae.vae.half().to(self.device).eval()
        self.vae.vae.requires_grad_(False)
        if self.skip_eager_unet:
            self.eager_unet_model = None
            self.unet_dtype = torch.float16
        else:
            self.unet.model = self.unet.model.half().to(self.device).eval()
            self.unet.model.requires_grad_(False)
            self.eager_unet_model = self.unet.model
            self.unet_dtype = self.unet.model.dtype
        self.eager_vae_model = self.vae.vae
        self.vae_dtype = self.vae.vae.dtype
        self.unet_in_channels = int(
            getattr(
                getattr(self.unet.model, "config", None),
                "in_channels",
                getattr(getattr(self.unet.model, "conv_in", None), "in_channels", 8),
            )
        )
        self.unet.model_dtype = self.unet_dtype
        self.vae.runtime_dtype = self.vae_dtype
        mark("eager models to GPU fp16")
        self.vae_backend = load_vae_trt_decoder(
            device=self.device,
            scaling_factor=self.vae.scaling_factor,
            vae_module=self.vae.vae,
        )
        self.vae.set_decode_backend(self.vae_backend)
        self.vae_decode_backend_name = self.vae.get_decode_backend_name()
        if self.vae.has_decode_backend():
            print(f"✅ VAE decode backend active: {self.vae_decode_backend_name}")
        else:
            print("ℹ️  VAE decode backend: PyTorch")
        
        mark("VAE decode backend")
        self.audio_processor = AudioProcessor(feature_extractor_path=self.args.whisper_dir)
        weight_dtype = self.unet_dtype
        self.whisper = WhisperModel.from_pretrained(self.args.whisper_dir)
        self.whisper = self.whisper.to(device=self.device, dtype=weight_dtype).eval()
        self.whisper.requires_grad_(False)
        mark("whisper")
        
        if self.args.version == "v15":
            self.fp = FaceParsing(
                left_cheek_width=self.args.left_cheek_width,
                right_cheek_width=self.args.right_cheek_width
            )
        else:
            self.fp = FaceParsing()
        
        self.timesteps = torch.tensor([0], device=self.device)
        
        mark("face parsing")
        print("✅ Models loaded!")
        
        self._activate_unet_backend()
        mark("UNet backend")
        self.compile_models()
        mark("compile")
        self._warm_runtime_paths()

    def _skip_eager_unet_requested(self):
        """MUSETALK_SKIP_EAGER_UNET=1 is honoured only for strict, checked r5 stagewise
        serving on CUDA (fallback forbidden, engine SHA and exact probe verification on);
        anything else is a configuration error, never a silent eager fallback.
        Unset (auto, e.g. a manual restart without the boot environment): skip only when
        the checkpoint is absent (the worker was installed without it) and the strict
        conditions hold; otherwise load the eager UNet exactly as before."""
        value = os.getenv("MUSETALK_SKIP_EAGER_UNET", "").strip()
        if value not in {"", "0", "1"}:
            raise RuntimeError("MUSETALK_SKIP_EAGER_UNET must be exactly 0 or 1")
        if value == "0":
            return False
        if value == "" and Path(self.args.unet_model_path).is_file():
            return False
        required = {  # name: (effective value required, default when unset)
            "MUSETALK_UNET_BACKEND": ("trt_stagewise", ""),
            "MUSETALK_TRT_FALLBACK": ("0", ""),
            "MUSETALK_UNET_STAGEWISE_VERIFY_SHA": ("1", "1"),
            "MUSETALK_UNET_STAGEWISE_PROBE_CHECK": ("1", "1"),
            "MUSETALK_UNET_STAGEWISE_PROBE_TOL": ("0", "0"),
        }
        wrong = [key for key, (expected, default) in required.items() if os.getenv(key, default).strip() != expected]
        if self.device.type != "cuda" or wrong:
            if value == "":
                return False  # Auto: not strict r5, so the (missing) checkpoint load fails as before.
            raise RuntimeError("Skipping the eager UNet requires CUDA and strict checked stagewise r5 "
                               "(fallback forbidden); unmet: " + ", ".join(wrong or ["cuda"]))
        if value == "":
            print("ℹ️  Eager UNet checkpoint absent and strict r5 stagewise active: serving without it")
        return True

    @staticmethod
    def _env_enabled(name, default="1"):
        value = os.getenv(name, default).strip().lower()
        return value not in {"0", "false", "no", "off"}

    def _compile_mode_candidates(self, module_name):
        raw_modes = (
            os.getenv(f"MUSETALK_COMPILE_{module_name.upper()}_MODES")
            or os.getenv("MUSETALK_COMPILE_MODES")
            or os.getenv("MUSETALK_COMPILE_MODE")
            or "reduce-overhead,max-autotune"
        )
        candidates = []
        seen = set()
        for token in raw_modes.split(","):
            mode = token.strip()
            if not mode:
                continue
            normalized = mode.lower()
            if normalized in {"default", "none"}:
                normalized = "default"
            if normalized in seen:
                continue
            candidates.append(normalized)
            seen.add(normalized)
        if not candidates:
            candidates.append("reduce-overhead")
        return candidates

    def _compile_warmup_batches(self):
        raw_batches = os.getenv("MUSETALK_COMPILE_WARMUP_BATCHES")
        if raw_batches is None:
            return self._default_compile_shape_batches()

        batches = self._parse_batch_size_list(raw_batches)
        return batches or self._default_compile_shape_batches()

    def _log_compile_failure(self, label, mode, exc):
        mode_label = "default" if mode == "default" else mode
        print(
            f"   ⚠️ {label} compile failed ({mode_label}): "
            f"{type(exc).__name__}: {exc!r}"
        )
        if self._env_enabled("MUSETALK_COMPILE_TRACEBACK", "0"):
            traceback.print_exc()

    def _compile_module_with_fallback(self, label, module, fullgraph=False):
        for mode in self._compile_mode_candidates(label):
            try:
                kwargs = {"fullgraph": fullgraph}
                if mode != "default":
                    kwargs["mode"] = mode
                compiled = torch.compile(module, **kwargs)
                print(f"   ✅ {label} compiled ({'default' if mode == 'default' else mode})")
                return compiled, mode
            except Exception as exc:
                self._log_compile_failure(label, mode, exc)
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.reset()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return module, None

    def _warm_compiled_unet(self, batches):
        print("🔧 Warming compiled UNet...")
        for bs in batches:
            try:
                with torch.no_grad():
                    dw = torch.randn(bs, 50, 384, device=self.device, dtype=self.unet_dtype)
                    dl = torch.randn(
                        bs,
                        self.unet_in_channels,
                        32,
                        32,
                        device=self.device,
                        dtype=self.unet_dtype,
                    )
                    af = self.pe(dw)
                    _ = self.unet.model(
                        dl,
                        self.timesteps,
                        encoder_hidden_states=af,
                    ).sample
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                print(f"   ✅ UNet warmup bs={bs}")
            except Exception as exc:
                print(f"   ⚠️ UNet warmup bs={bs}: {type(exc).__name__}: {exc!r}")
                if self._env_enabled("MUSETALK_COMPILE_TRACEBACK", "0"):
                    traceback.print_exc()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return False
        return True

    def _warm_compiled_vae(self, batches):
        print("🔧 Warming compiled VAE...")
        for bs in batches:
            try:
                with torch.no_grad():
                    latents = torch.randn(bs, 4, 32, 32, device=self.device, dtype=self.vae_dtype)
                    _ = self.vae.decode_latents_tensor(latents)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                print(f"   ✅ VAE warmup bs={bs}")
            except Exception as exc:
                print(f"   ⚠️ VAE warmup bs={bs}: {type(exc).__name__}: {exc!r}")
                if self._env_enabled("MUSETALK_COMPILE_TRACEBACK", "0"):
                    traceback.print_exc()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return False
        return True

    def _activate_unet_backend(self):
        self.unet_backend = load_unet_trt_backend(device=self.device)
        if self.unet_backend is None:
            if getattr(self, "skip_eager_unet", False):
                raise RuntimeError("Eager UNet skipped but no TensorRT UNet backend loaded")
            print("ℹ️  UNet backend: PyTorch")
            return

        if getattr(self, "skip_eager_unet", False) and (
            getattr(self.unet_backend, "name", None) != "tensorrt_unet_stagewise"
            or getattr(self.unet_backend, "variant", None) != "srccache"
            or getattr(self.unet_backend, "batch", None) != 16
            or getattr(self.unet_backend, "dtype", None) != torch.float16
        ):
            raise RuntimeError("Eager UNet skipped but the checked FP16 srccache bs16 stagewise backend did not load")
        self.unet.model = self.unet_backend
        self.unet_backend_name = getattr(self.unet_backend, "name", "tensorrt_unet")
        self.unet_compiled = False
        print(f"✅ UNet backend active: {self.unet_backend_name}")
        if self._env_enabled("MUSETALK_FREE_EAGER_UNET", "0"):
            # Added code (300 fps plan item 0.6/2.3): the TensorRT UNet
            # backends carry their own weights, so the eager FP16 UNet
            # (~1.7 GB VRAM) is only kept alive by this reference. Default 0
            # keeps it resident exactly as before.
            self.eager_unet_model = None
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("ℹ️  Eager UNet released (MUSETALK_FREE_EAGER_UNET=1)")

    def compile_models(self):
        """Compile UNet and VAE with per-module fallback instead of all-or-nothing restore."""
        if not self._env_enabled("MUSETALK_COMPILE", "0"):
            print("ℹ️  torch.compile disabled (set MUSETALK_COMPILE=1 to enable)")
            return

        if not hasattr(torch, 'compile'):
            print("⚠️  torch.compile requires PyTorch >= 2.0")
            return

        if self.unet_compiled or self.vae_compiled:
            print("ℹ️  torch.compile already applied")
            return

        print("🔧 Compiling UNet + VAE with per-module fallback (first run will be slow)...")

        eager_unet_model = self.eager_unet_model or self.unet.model
        eager_vae_model = self.eager_vae_model or self.vae.vae
        warmup_batches = self._compile_warmup_batches()
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()

        if self.unet_backend is not None:
            print(
                "ℹ️  UNet compile skipped "
                f"({self.unet_backend_name} backend active)"
            )
        elif self._env_enabled("MUSETALK_COMPILE_UNET", "1"):
            compiled_unet, unet_mode = self._compile_module_with_fallback(
                label="UNet",
                module=eager_unet_model,
                fullgraph=False,
            )
            if unet_mode is not None:
                self.unet.model = compiled_unet
                self.unet_compiled = self._warm_compiled_unet(warmup_batches)
                if not self.unet_compiled:
                    print("⚠️ UNet compile warmup failed; restoring eager UNet")
                    self.unet.model = eager_unet_model
            else:
                self.unet.model = eager_unet_model
        else:
            print("ℹ️  UNet compile disabled (set MUSETALK_COMPILE_UNET=1 to enable)")

        if self.vae.has_decode_backend():
            print(
                "ℹ️  VAE compile skipped "
                f"({self.vae.get_decode_backend_name()} decode backend active)"
            )
            self.vae_compiled = False
        elif self._env_enabled("MUSETALK_COMPILE_VAE", "1"):
            compiled_vae, vae_mode = self._compile_module_with_fallback(
                label="VAE",
                module=eager_vae_model,
                fullgraph=False,
            )
            if vae_mode is not None:
                self.vae.vae = compiled_vae
                self.vae_compiled = self._warm_compiled_vae(warmup_batches)
                if not self.vae_compiled:
                    print("⚠️ VAE compile warmup failed; restoring eager VAE")
                    self.vae.vae = eager_vae_model
            else:
                self.vae.vae = eager_vae_model
        else:
            print("ℹ️  VAE compile disabled (set MUSETALK_COMPILE_VAE=1 to enable)")

        self.models_compiled = self.unet_compiled or self.vae_compiled

        if self.models_compiled:
            compiled_parts = []
            if self.unet_compiled:
                compiled_parts.append("UNet")
            if self.vae_compiled:
                compiled_parts.append("VAE")
            print(f"✅ Model compilation complete ({', '.join(compiled_parts)})")
        else:
            print("⚠️ No models compiled successfully; continuing in eager mode")

    def _warm_runtime_paths(self):
        """Warm Whisper and PE paths so the first live HLS request pays less cold-start cost."""
        if os.getenv("MUSETALK_WARM_RUNTIME", "1").strip().lower() not in {"1", "true", "yes", "on"}:
            print("ℹ️  runtime warmup disabled (set MUSETALK_WARM_RUNTIME=1 to enable)")
            return

        try:
            print("🔧 Warming audio + Whisper runtime path...")
            dummy_audio = np.zeros(16000, dtype=np.float32)
            input_features = self.audio_processor.feature_extractor(
                dummy_audio,
                return_tensors="pt",
                sampling_rate=16000,
            ).input_features.to(device=self.device, dtype=self.unet_dtype)
            with torch.no_grad():
                _ = self.whisper.encoder(input_features, output_hidden_states=True).hidden_states
                dummy_audio_batch = torch.randn(1, 50, 384, device=self.device, dtype=self.unet_dtype)
                _ = self.pe(dummy_audio_batch)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            print("✅ Audio + Whisper warmup complete")
        except Exception as exc:
            print(f"⚠️  Audio + Whisper warmup failed: {exc}")
        mark = getattr(self, "_startup_mark", None) or (lambda label: None)
        mark("audio + Whisper warmup")
        self._warm_uploaded_audio_path()
        mark("uploaded-audio warmup")

    def _warm_uploaded_audio_path(self):
        """Run the exact per-request audio path (file decode + resample, Whisper
        chunking) once at startup. On a fresh RTX 3090 worker the first request
        otherwise spent ~24.5 s in "Audio processing" (one-time JIT/kernel setup)
        versus ~1 s afterwards."""
        if os.getenv("MUSETALK_WARM_UPLOADED_AUDIO", "1").strip().lower() not in {"1", "true", "yes", "on"}:
            return
        try:
            import tempfile
            import soundfile as sf

            started = time.time()
            for rate in (24000, 44100):  # Common TTS / upload sample rates.
                with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                    tone = (0.1 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate)).astype(np.float32)
                    sf.write(tmp.name, tone, rate)
                    features, length = self.audio_processor.get_audio_feature(tmp.name, weight_dtype=self.unet_dtype)
                    with torch.no_grad():
                        _ = self.audio_processor.get_whisper_chunk(
                            features, self.device, self.unet_dtype, self.whisper, length, fps=25,
                            audio_padding_length_left=2, audio_padding_length_right=2,
                        )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            print(f"✅ Uploaded-audio path warmup complete ({time.time() - started:.1f}s)")
        except Exception as exc:
            print(f"⚠️  Uploaded-audio path warmup failed: {exc}")
    
    def _get_or_load_avatar(self, avatar_id, batch_size):
        """Get avatar from cache or load from disk"""
        avatar = self.avatar_cache.get(avatar_id)
        
        if avatar is not None:
            # ✅ FIX: Update batch_size even for cached avatars
            if avatar.batch_size != batch_size:
                print(f"🔄 Updating batch_size for {avatar_id}: {avatar.batch_size} → {batch_size}")
                avatar.batch_size = batch_size
            return avatar
        
        if not self._ensure_avatar_available(avatar_id, batch_size=batch_size):
            raise ValueError(f"Avatar {avatar_id} not found. Run preparation first.")

        with self._get_avatar_load_lock(avatar_id):
            # Another request may have loaded the avatar while we were waiting.
            avatar = self.avatar_cache.get(avatar_id)
            if avatar is not None:
                if avatar.batch_size != batch_size:
                    print(f"🔄 Updating batch_size for {avatar_id}: {avatar.batch_size} → {batch_size}")
                    avatar.batch_size = batch_size
                return avatar

            print(f"📂 Loading avatar {avatar_id} from disk...")
            
            # Create APIAvatar with explicit parameters
            avatar = APIAvatar(
                avatar_id=avatar_id,
                video_path="",
                bbox_shift=0,
                batch_size=batch_size,  # Use requested batch_size
                vae=self.vae,
                unet=self.unet,
                pe=self.pe,
                fp=self.fp,
                args=self.args,
                preparation=False,
                force_recreate=False
            )
            
            memory_usage_mb = self._estimate_avatar_cache_memory_mb(avatar)
            self.avatar_cache.put(avatar_id, avatar, memory_usage_mb)
            
            return avatar

    def _estimate_avatar_cache_memory_mb(self, avatar):
        if hasattr(avatar, "estimate_memory_usage_mb"):
            try:
                estimated_mb = float(avatar.estimate_memory_usage_mb())
                if estimated_mb > 0:
                    return estimated_mb
            except Exception as exc:
                print(f"⚠️  Failed to estimate avatar cache footprint for {getattr(avatar, 'avatar_id', 'unknown')}: {exc}")
        return 500.0

    def _get_avatar_load_lock(self, avatar_id):
        """Return a per-avatar lock so cold loads only happen once."""
        with self.avatar_load_locks_lock:
            lock = self.avatar_load_locks.get(avatar_id)
            if lock is None:
                lock = threading.RLock()
                self.avatar_load_locks[avatar_id] = lock
            return lock

    def _get_avatar_cache_info(self, avatar_id):
        if hasattr(self.avatar_cache, "peek"):
            return self.avatar_cache.peek(avatar_id)
        return None

    def _snapshot_avatar_warmup_locked(self, entry, include_future=False):
        payload = {}
        for key, value in entry.items():
            if key == "future":
                continue
            if key == "timings" and isinstance(value, dict):
                payload[key] = dict(value)
            elif key == "cache" and isinstance(value, dict):
                payload[key] = dict(value)
            else:
                payload[key] = value
        if include_future:
            payload["_future"] = entry.get("future")
        return payload

    def _update_avatar_warmup(self, avatar_id, request_id, **fields):
        with self.avatar_warmups_lock:
            entry = self.avatar_warmups.get(avatar_id)
            if entry is None or entry.get("request_id") != request_id:
                return
            timings = fields.pop("timings", None)
            if timings:
                entry.setdefault("timings", {}).update(timings)
            entry.update(fields)
            entry["updated_at"] = time.time()

    def warm_avatar_async(self, avatar_id, batch_size=2):
        """Start or join a process-local avatar cache warmup."""
        batch_size = max(1, int(batch_size))
        cache_info = self._get_avatar_cache_info(avatar_id)
        disk_prepared = os.path.exists(self._avatar_latents_path(avatar_id))
        s3_enabled = bool(getattr(self.avatar_s3_store, "enabled", False))

        if cache_info is not None:
            return {
                "avatar_id": avatar_id,
                "status": "ready",
                "cached": True,
                "disk_prepared": disk_prepared,
                "s3_enabled": s3_enabled,
                "s3_restore_required": False,
                "batch_size": batch_size,
                "cache": cache_info,
                "timings": {},
                "deduped": False,
                "_future": None,
            }

        with self.avatar_warmups_lock:
            entry = self.avatar_warmups.get(avatar_id)
            if entry is not None:
                future = entry.get("future")
                if future is not None and not future.done():
                    payload = self._snapshot_avatar_warmup_locked(entry, include_future=True)
                    payload["deduped"] = True
                    return payload

            request_id = f"warm_{uuid.uuid4().hex[:8]}"
            now = time.time()
            entry = {
                "avatar_id": avatar_id,
                "request_id": request_id,
                "status": "queued",
                "cached": False,
                "disk_prepared": disk_prepared,
                "s3_enabled": s3_enabled,
                "s3_restore_required": s3_enabled and not disk_prepared,
                "batch_size": batch_size,
                "submitted_at": now,
                "started_at": None,
                "updated_at": now,
                "completed_at": None,
                "error": None,
                "timings": {},
                "cache": None,
            }
            self.avatar_warmups[avatar_id] = entry

            future = self.avatar_warm_executor.submit(
                self._avatar_warm_worker,
                avatar_id,
                batch_size,
                request_id,
            )
            entry["future"] = future
            payload = self._snapshot_avatar_warmup_locked(entry, include_future=True)
            payload["deduped"] = False
            return payload

    def _avatar_warm_worker(self, avatar_id, batch_size, request_id):
        wall_started_at = time.time()
        total_start = time.monotonic()
        self._update_avatar_warmup(
            avatar_id,
            request_id,
            status="checking",
            started_at=wall_started_at,
        )

        try:
            cache_info = self._get_avatar_cache_info(avatar_id)
            if cache_info is not None:
                self._update_avatar_warmup(
                    avatar_id,
                    request_id,
                    status="ready",
                    cached=True,
                    cache=cache_info,
                    disk_prepared=os.path.exists(self._avatar_latents_path(avatar_id)),
                    s3_restore_required=False,
                    completed_at=time.time(),
                    timings={"total_seconds": time.monotonic() - total_start},
                )
                return self.get_avatar_cache_status(avatar_id)

            local_before = os.path.exists(self._avatar_latents_path(avatar_id))
            s3_enabled = bool(getattr(self.avatar_s3_store, "enabled", False))
            if local_before:
                self._update_avatar_warmup(
                    avatar_id,
                    request_id,
                    status="loading_into_memory",
                    disk_prepared=True,
                    s3_restore_required=False,
                )
            elif s3_enabled:
                self._update_avatar_warmup(
                    avatar_id,
                    request_id,
                    status="restoring_from_s3",
                    disk_prepared=False,
                    s3_restore_required=True,
                )
            else:
                self._update_avatar_warmup(
                    avatar_id,
                    request_id,
                    status="checking",
                    disk_prepared=False,
                    s3_restore_required=False,
                )

            exists_start = time.monotonic()
            exists = self._ensure_avatar_available(avatar_id, batch_size=batch_size)
            existence_check_seconds = time.monotonic() - exists_start
            local_after = os.path.exists(self._avatar_latents_path(avatar_id))
            s3_restore_seconds = existence_check_seconds if (not local_before and s3_enabled) else 0.0

            self._update_avatar_warmup(
                avatar_id,
                request_id,
                disk_prepared=local_after,
                s3_restore_required=s3_enabled and not local_after,
                timings={
                    "existence_check_seconds": existence_check_seconds,
                    "s3_restore_seconds": s3_restore_seconds,
                },
            )

            if not exists:
                raise ValueError(f"Avatar '{avatar_id}' not found locally or in S3.")

            self._update_avatar_warmup(
                avatar_id,
                request_id,
                status="loading_into_memory",
                disk_prepared=True,
                s3_restore_required=False,
            )

            load_start = time.monotonic()
            self._get_or_load_avatar(avatar_id, batch_size)
            avatar_load_seconds = time.monotonic() - load_start
            cache_info = self._get_avatar_cache_info(avatar_id)

            self._update_avatar_warmup(
                avatar_id,
                request_id,
                status="ready",
                cached=cache_info is not None,
                cache=cache_info,
                s3_restore_required=False,
                completed_at=time.time(),
                timings={
                    "avatar_load_seconds": avatar_load_seconds,
                    "total_seconds": time.monotonic() - total_start,
                },
            )
            return self.get_avatar_cache_status(avatar_id)
        except Exception as exc:
            error_text = str(exc) or exc.__class__.__name__
            self._update_avatar_warmup(
                avatar_id,
                request_id,
                status="failed",
                cached=False,
                disk_prepared=os.path.exists(self._avatar_latents_path(avatar_id)),
                s3_restore_required=bool(getattr(self.avatar_s3_store, "enabled", False))
                and not os.path.exists(self._avatar_latents_path(avatar_id)),
                completed_at=time.time(),
                error=error_text,
                timings={"total_seconds": time.monotonic() - total_start},
            )
            print(f"❌ Avatar warmup failed avatar_id={avatar_id}: {error_text}")
            return self.get_avatar_cache_status(avatar_id)

    def get_avatar_cache_status(self, avatar_id):
        """Return process-local cache/warmup state without triggering S3 restore."""
        cache_info = self._get_avatar_cache_info(avatar_id)
        disk_prepared = os.path.exists(self._avatar_latents_path(avatar_id))
        s3_enabled = bool(getattr(self.avatar_s3_store, "enabled", False))

        with self.avatar_warmups_lock:
            entry = self.avatar_warmups.get(avatar_id)
            warmup_payload = (
                self._snapshot_avatar_warmup_locked(entry, include_future=False)
                if entry is not None
                else None
            )

        if cache_info is not None:
            return {
                "avatar_id": avatar_id,
                "status": "ready",
                "cached": True,
                "disk_prepared": disk_prepared,
                "s3_enabled": s3_enabled,
                "s3_restore_required": False,
                "cache": cache_info,
                "warmup": warmup_payload,
            }

        if warmup_payload is not None:
            warmup_payload["cached"] = False
            warmup_payload["disk_prepared"] = disk_prepared or bool(warmup_payload.get("disk_prepared"))
            warmup_payload["s3_enabled"] = s3_enabled
            warmup_payload["s3_restore_required"] = (
                s3_enabled and not bool(warmup_payload.get("disk_prepared"))
            )
            return warmup_payload

        return {
            "avatar_id": avatar_id,
            "status": "not_cached" if disk_prepared else "missing",
            "cached": False,
            "disk_prepared": disk_prepared,
            "s3_enabled": s3_enabled,
            "s3_restore_required": s3_enabled and not disk_prepared,
            "cache": None,
            "warmup": None,
        }

    def get_avatar_warmup_stats(self):
        with self.avatar_warmups_lock:
            warmups = [
                self._snapshot_avatar_warmup_locked(entry, include_future=False)
                for entry in self.avatar_warmups.values()
            ]
        return {
            "active": len([entry for entry in warmups if entry.get("status") not in {"ready", "failed"}]),
            "total_tracked": len(warmups),
            "warmups": warmups,
        }
    
    def prepare_avatar(
        self,
        avatar_id,
        video_path,
        bbox_shift=0,
        batch_size=20,
        force_recreate=False,
        idle_video_path=None,
    ):
        """Prepare avatar (one-time operation)"""
        exists = self._avatar_exists(avatar_id)
        
        if exists and not force_recreate:
            print(f"✅ Avatar {avatar_id} already prepared")
            return {"already_prepared": True, "s3_uploaded": False, "s3_key": None}
        
        print(f"🔨 Preparing avatar {avatar_id}...")
        
        # ✅ Create APIAvatar with preparation=True
        avatar = APIAvatar(
            avatar_id=avatar_id,
            video_path=video_path,
            bbox_shift=bbox_shift if self.args.version == "v1" else 0,
            batch_size=batch_size,
            vae=self.vae,
            unet=self.unet,
            pe=self.pe,
            fp=self.fp,
            args=self.args,
            preparation=True,  # Prepare materials
            force_recreate=force_recreate,
            idle_video_path=idle_video_path,
        )

        avatar_dir = Path(self._avatar_dir(avatar_id))
        s3_uploaded = self.avatar_s3_store.upload_avatar_dir(avatar_id, avatar_dir)
        if self.avatar_s3_store.enabled and not s3_uploaded:
            print(
                f"⚠️  Avatar {avatar_id} prepared locally, but S3 persistence did not complete. "
                "Check /stats avatar_s3 metrics and server logs."
            )
        print(f"✅ Avatar {avatar_id} prepared and saved to disk")
        return {
            "already_prepared": False,
            "s3_uploaded": bool(s3_uploaded),
            "s3_key": (
                self.avatar_s3_store._object_key(avatar_id)
                if s3_uploaded else None
            ),
        }
    
    def _inference_worker(self, request_id, avatar_id, audio_path, batch_size, output_name, fps):
        """Worker function for inference"""
        print(f"🎬 [{request_id}] Starting inference for {avatar_id}")
        
        try:
            with self.gpu_memory.allocate(batch_size):
                avatar = self._get_or_load_avatar(avatar_id, batch_size)
                
                # ✅ Pass models explicitly (no globals!)
                # One name for both the render and the reported path (a None output_name used to
                # render to a random name but report vid_output/None.mp4, so /download 404ed).
                output_name = output_name or f"{avatar_id}_{uuid.uuid4().hex[:8]}"
                with self.model_lock:
                    avatar.inference(
                        audio_path=audio_path,
                        audio_processor=self.audio_processor,
                        whisper=self.whisper,
                        timesteps=self.timesteps,
                        device=self.device,
                        out_vid_name=output_name,
                        fps=fps,
                        skip_save_images=False
                    )
                
                if self.args.version == "v15":
                    output_path = f"./results/{self.args.version}/avatars/{avatar_id}/vid_output/{output_name}.mp4"
                else:
                    output_path = f"./results/avatars/{avatar_id}/vid_output/{output_name}.mp4"
                
                print(f"✅ [{request_id}] Complete: {output_path}")
                
                return {'success': True, 'output_path': output_path}
        
        except Exception as e:
            print(f"❌ [{request_id}] Failed: {e}")
            import traceback
            traceback.print_exc()
            return {'success': False, 'error': str(e)}
    
    def generate_async(self, avatar_id, audio_path, batch_size=2, output_name=None, fps=25, callback=None):
        """Submit inference request (non-blocking)"""
        
        # ✅ PRE-FLIGHT CHECK: Verify avatar exists before queuing
        if not self._ensure_avatar_available(avatar_id, batch_size=batch_size):
            raise ValueError(
                f"Avatar '{avatar_id}' not found. "
                f"Please prepare it first using POST /avatars/prepare"
            )
        
        request_id = f"gen_{uuid.uuid4().hex[:8]}"
        
        future = self.executor.submit(
            self._inference_worker,
            request_id, avatar_id, audio_path, batch_size, output_name, fps
        )
        
        with self.request_lock:
            self.active_requests[request_id] = {
                'avatar_id': avatar_id,
                'status': 'processing',
                'future': future
            }
        
        if callback:
            future.add_done_callback(lambda f: callback(request_id, f.result()))
        
        print(f"📥 [{request_id}] Queued for {avatar_id}")
        return request_id
    
    def _avatar_exists(self, avatar_id):
        """Check if avatar exists on disk"""
        path = self._avatar_latents_path(avatar_id)
        if os.path.exists(path):
            return True
        if self._restore_avatar_from_s3_if_needed(avatar_id):
            return os.path.exists(path)
        return False

    def _ensure_avatar_available(self, avatar_id, batch_size=20):
        """Ensure an avatar exists locally, restoring from S3 or rebuilding from retained uploads."""
        if self._avatar_exists(avatar_id):
            return True

        if not self._last_avatar_restore_was_s3_miss(avatar_id):
            return False

        avatar_lock = self._get_avatar_load_lock(avatar_id)
        with avatar_lock:
            if self._avatar_exists(avatar_id):
                return True
            if not self._last_avatar_restore_was_s3_miss(avatar_id):
                return False

            source_paths = self._find_retained_avatar_source_paths(avatar_id)
            if source_paths is None:
                print(
                    f"⚠️  Avatar {avatar_id} missing locally and in S3, "
                    "but no retained upload source was found for rebuild"
                )
                return False

            video_path, idle_video_path = source_paths
            print(
                f"♻️  Avatar {avatar_id} missing locally and S3 returned 404; "
                f"rebuilding from retained source {video_path}"
            )
            try:
                self.prepare_avatar(
                    avatar_id=avatar_id,
                    video_path=str(video_path),
                    idle_video_path=str(idle_video_path) if idle_video_path else None,
                    bbox_shift=0,
                    batch_size=batch_size,
                    force_recreate=True,
                )
            except Exception as exc:
                print(f"❌ Avatar {avatar_id} rebuild after S3 miss failed: {exc}")
                if self._env_enabled("AVATAR_RECREATE_TRACEBACK", "0"):
                    traceback.print_exc()
                return False

            return os.path.exists(self._avatar_latents_path(avatar_id))

    def _last_avatar_restore_was_s3_miss(self, avatar_id):
        with self.avatar_restore_lock:
            return self.avatar_restore_results.get(avatar_id) == "miss"

    def _find_retained_avatar_source_paths(self, avatar_id):
        upload_dir = Path(os.getenv("AVATAR_SOURCE_UPLOAD_DIR", "./uploads/videos"))
        if not upload_dir.is_dir():
            return None

        talking = self._find_latest_retained_upload(upload_dir, avatar_id, "talking")
        if talking is None:
            return None

        idle = self._find_latest_retained_upload(upload_dir, avatar_id, "idle")
        return talking, idle

    @staticmethod
    def _find_latest_retained_upload(upload_dir, avatar_id, role):
        prefix = f"{avatar_id}_{role}_"
        candidates = [
            path
            for path in upload_dir.iterdir()
            if path.is_file() and path.name.startswith(prefix)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime)

    def _avatars_root(self):
        if self.args.version == "v15":
            return f"./results/{self.args.version}/avatars"
        return "./results/avatars"

    def _avatar_dir(self, avatar_id):
        return os.path.join(self._avatars_root(), avatar_id)

    def _avatar_latents_path(self, avatar_id):
        return os.path.join(self._avatar_dir(avatar_id), "latents.pt")

    def _restore_avatar_from_s3_if_needed(self, avatar_id):
        if not self.avatar_s3_store.enabled:
            return False

        if self._avatar_s3_restore_on_cooldown(avatar_id):
            return False

        avatar_lock = self._get_avatar_load_lock(avatar_id)
        with avatar_lock:
            if os.path.exists(self._avatar_latents_path(avatar_id)):
                with self.avatar_restore_lock:
                    self.avatar_restore_results[avatar_id] = "local"
                return True
            if self._avatar_s3_restore_on_cooldown(avatar_id):
                return False
            stats_before = self.avatar_s3_store.get_stats()
            misses_before = int(stats_before.get("download_misses", 0))
            restored = self.avatar_s3_store.download_avatar_dir(
                avatar_id=avatar_id,
                avatars_root=self._avatars_root_path(),
            )
            stats_after = self.avatar_s3_store.get_stats()
            misses_after = int(stats_after.get("download_misses", 0))
            with self.avatar_restore_lock:
                if restored:
                    self.avatar_restore_failed_at.pop(avatar_id, None)
                    self.avatar_restore_results[avatar_id] = "restored"
                elif misses_after > misses_before:
                    self.avatar_restore_failed_at[avatar_id] = time.monotonic()
                    self.avatar_restore_results[avatar_id] = "miss"
                else:
                    self.avatar_restore_failed_at[avatar_id] = time.monotonic()
                    self.avatar_restore_results[avatar_id] = "failed"
            return restored

    def _avatar_s3_restore_on_cooldown(self, avatar_id):
        if self.avatar_restore_retry_seconds <= 0:
            return False
        with self.avatar_restore_lock:
            last_failure = self.avatar_restore_failed_at.get(avatar_id)
        if last_failure is None:
            return False
        return (time.monotonic() - last_failure) < self.avatar_restore_retry_seconds

    def _avatars_root_path(self):
        return Path(self._avatars_root())
    
    def evict_avatar(self, avatar_id):
        """Manually evict avatar from cache"""
        return self.avatar_cache.evict(avatar_id, reason="Manual eviction")
    
    def get_request_status(self, request_id):
        """Check request status"""
        with self.request_lock:
            if request_id not in self.active_requests:
                return {'status': 'unknown'}
            
            req = self.active_requests[request_id]
            future = req['future']
            
            if future.done():
                try:
                    result = future.result()
                    return {'status': 'completed', 'result': result}
                except Exception as e:
                    return {'status': 'failed', 'error': str(e)}
            else:
                return {'status': 'processing'}
    
    def get_stats(self):
        """Get comprehensive statistics"""
        gpu_stats = self.gpu_memory.get_stats()
        cache_stats = self.avatar_cache.get_stats()
        
        with self.request_lock:
            active_count = len([r for r in self.active_requests.values() if not r['future'].done()])
        
        return {
            'gpu': gpu_stats,
            'cache': cache_stats,
            'avatar_s3': self.avatar_s3_store.get_stats(),
            'avatar_warmups': self.get_avatar_warmup_stats(),
            'active_requests': active_count,
            'total_requests': len(self.active_requests)
        }
    
    def shutdown(self):
        """Graceful shutdown"""
        print("🛑 Shutting down...")
        self.avatar_cache.stop_cleanup()
        self.executor.shutdown(wait=True)
        self.avatar_warm_executor.shutdown(wait=True)
        self.avatar_cache.clear_all()
        print("✅ Shutdown complete")
