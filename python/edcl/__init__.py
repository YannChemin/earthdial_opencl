"""EarthDial vision-language inference on OpenCL devices.

MODULE:     edcl (Python)
AUTHOR(S):  Yann Chemin
PURPOSE:    ctypes binding of libedcl: contexts, models, images, chat
            sessions with streaming, numpy in and out, no PyTorch.

SPDX-License-Identifier: Unlicense

Example::

    import edcl

    with edcl.Context() as ctx, ctx.load("RGB") as model:
        img = edcl.Image.read("scene.tif")
        with model.session() as s:
            print(s.chat([img], "Describe the image.")["answer"])
"""

import ctypes
import ctypes.util
import json
import os

import numpy as np

__all__ = [
    "ABI_VERSION",
    "Context",
    "Error",
    "Image",
    "Model",
    "Session",
    "default_models_dir",
    "fetch",
    "library_version",
    "weights_status",
]

#: ABI this module was written against (EDCL_ABI_VERSION in edcl.h).
ABI_VERSION = 0

_ERRLEN = 1024


class Error(RuntimeError):
    """A libedcl call failed; ``code`` is the negative EDCL_E* value."""

    def __init__(self, message, code=-1):
        super().__init__(message)
        self.code = code


# Structures mirroring include/edcl.h.
_progress_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_double, ctypes.c_char_p)
_log_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p)
_token_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_char_p)


class _CtxOptions(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_char_p),
        ("profile", ctypes.c_int),
        ("precision", ctypes.c_int),
        ("verbose", ctypes.c_int),
        ("metamonitor", ctypes.c_int),
        ("progress", _progress_fn),
        ("log", _log_fn),
        ("user", ctypes.c_void_p),
    ]


class _ModelOptions(ctypes.Structure):
    _fields_ = [
        ("weights", ctypes.c_int),
        ("max_context", ctypes.c_int),
        ("prefill_chunk", ctypes.c_int),
        ("download", ctypes.c_int),
    ]


class _ModelInfo(ctypes.Structure):
    _fields_ = [
        ("variant", ctypes.c_char * 32),
        ("weights", ctypes.c_char * 8),
        ("vocab_size", ctypes.c_int),
        ("image_size", ctypes.c_int),
        ("tokens_per_tile", ctypes.c_int),
        ("max_tiles", ctypes.c_int),
        ("device_bytes", ctypes.c_size_t),
    ]


class _ReadOptions(ctypes.Structure):
    _fields_ = [
        ("bands", ctypes.POINTER(ctypes.c_int)),
        ("nbands", ctypes.c_int),
        ("norm", ctypes.c_int),
        ("stretch", ctypes.c_int),
        ("stretch_lo", ctypes.c_double),
        ("stretch_hi", ctypes.c_double),
        ("tiling", ctypes.c_int),
        ("max_tiles", ctypes.c_int),
        ("pool", ctypes.c_int),
        ("uhi_resize", ctypes.c_int),
    ]


class _GenOptions(ctypes.Structure):
    _fields_ = [
        ("max_new_tokens", ctypes.c_int),
        ("min_new_tokens", ctypes.c_int),
        ("num_beams", ctypes.c_int),
        ("length_penalty", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_int),
        ("seed", ctypes.c_uint64),
        ("box_scale", ctypes.c_double),
        ("on_token", _token_fn),
        ("user", ctypes.c_void_p),
    ]


_P = ctypes.c_void_p
_S = ctypes.c_char_p
_I = ctypes.c_int
_SZ = ctypes.c_size_t


def _load_library():
    path = os.environ.get("EDCL_LIBRARY") or ctypes.util.find_library("edcl")
    if not path:
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (
            os.path.join(here, "..", "..", "build", "libedcl.so.0"),
            "libedcl.so.0",
        ):
            if os.path.exists(cand) or "/" not in cand:
                path = cand
                break
    try:
        lib = ctypes.CDLL(path)
    except OSError as e:
        raise Error(
            "Cannot load libedcl ({}); install libedcl0 or set EDCL_LIBRARY.".format(e)
        ) from e
    sigs = {
        "edcl_version": (_S, []),
        "edcl_abi_version": (_I, []),
        "edcl_ctx_options_default": (None, [_P]),
        "edcl_ctx_create": (_P, [_P, _P, _SZ]),
        "edcl_ctx_destroy": (None, [_P]),
        "edcl_ctx_device_name": (_S, [_P]),
        "edcl_ctx_platform_name": (_S, [_P]),
        "edcl_ctx_profile": (_I, [_P]),
        "edcl_ctx_profile_reason": (_S, [_P]),
        "edcl_profile_name": (_S, [_I]),
        "edcl_profile_parse": (_I, [_S]),
        "edcl_precision_parse": (_I, [_S]),
        "edcl_weights_parse": (_I, [_S]),
        "edcl_default_models_dir": (_I, [_P, _SZ]),
        "edcl_weights_status": (_I, [_S, _I, ctypes.POINTER(_I)]),
        "edcl_fetch": (_I, [_S, _progress_fn, _P, _P, _SZ]),
        "edcl_model_options_default": (None, [_P]),
        "edcl_model_load": (_P, [_P, _S, _P, _P, _SZ]),
        "edcl_model_free": (None, [_P]),
        "edcl_model_info": (_I, [_P, _P]),
        "edcl_norm_parse": (_I, [_S]),
        "edcl_ms_pool_parse": (_I, [_S]),
        "edcl_read_options_default": (None, [_P]),
        "edcl_image_read": (_I, [_S, _P, ctypes.POINTER(_P), _P, _SZ]),
        "edcl_image_from_array": (
            _I,
            [_P, _I, _I, _I, _I, _I, _P, ctypes.POINTER(_P), _P, _SZ],
        ),
        "edcl_image_free": (None, [_P]),
        "edcl_image_size": (_I, [_P, ctypes.POINTER(_I), ctypes.POINTER(_I), ctypes.POINTER(_I)]),
        "edcl_image_tiles": (_I, [_P]),
        "edcl_image_geotransform": (_I, [_P, ctypes.POINTER(ctypes.c_double)]),
        "edcl_image_wkt": (_S, [_P]),
        "edcl_image_pixels": (ctypes.POINTER(ctypes.c_float), [_P, ctypes.POINTER(_I), ctypes.POINTER(_I)]),
        "edcl_gen_options_default": (None, [_P]),
        "edcl_session_create": (_P, [_P, _P, _SZ]),
        "edcl_session_free": (None, [_P]),
        "edcl_chat": (_I, [_P, ctypes.POINTER(_P), _I, _S, _P, ctypes.POINTER(_P), _P, _SZ]),
        "edcl_answer_text": (_S, [_P]),
        "edcl_answer_json": (_S, [_P]),
        "edcl_answer_geojson": (_S, [_P]),
        "edcl_answer_free": (None, [_P]),
        "edcl_tokenize": (_I, [_P, _S, _I, ctypes.POINTER(_I), _I]),
        "edcl_detokenize": (_I, [_P, ctypes.POINTER(_I), _I, _I, _P, _SZ]),
    }
    for name, (res, args) in sigs.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args
    abi = lib.edcl_abi_version()
    if abi != ABI_VERSION:
        raise Error(
            "libedcl ABI {} does not match the edcl module (ABI {}); "
            "install matching libedcl0 and python3-edcl versions.".format(abi, ABI_VERSION)
        )
    return lib


_lib = _load_library()


def _s(x):
    return x.encode() if isinstance(x, str) else x


def _dec(b):
    return b.decode("utf-8", "replace") if b else ""


def _check(rc, err):
    if rc < 0:
        raise Error(_dec(err.value) or "libedcl error {}".format(rc), rc)
    return rc


def _parse(fn, value, what):
    if isinstance(value, int):
        return value
    v = fn(_s(value))
    if v < 0:
        raise Error("Unknown {}: {}".format(what, value))
    return v


def _wrap_progress(cb):
    if cb is None:
        return _progress_fn()
    return _progress_fn(lambda user, frac, stage: cb(frac, _dec(stage)))


def library_version():
    """Version string of the loaded libedcl."""
    return _dec(_lib.edcl_version())


def default_models_dir():
    """Directory holding the models ($EDCL_MODELS or ~/models/earthdial)."""
    buf = ctypes.create_string_buffer(4096)
    if _lib.edcl_default_models_dir(buf, len(buf)) < 0:
        raise Error("Cannot determine the models directory.")
    return _dec(buf.value)


def weights_status(variant, weights="q8"):
    """Return "missing", "unconverted" or "present" for a variant."""
    st = ctypes.c_int()
    w = _parse(_lib.edcl_weights_parse, weights, "weights")
    if _lib.edcl_weights_status(_s(variant), w, ctypes.byref(st)) < 0:
        raise Error("Unknown variant: {}".format(variant))
    return ("missing", "unconverted", "present")[st.value]


def fetch(variant, progress=None):
    """Download a variant's safetensors (refused when EDCL_OFFLINE=1).

    :param progress: callable(fraction, stage), or None.
    """
    err = ctypes.create_string_buffer(_ERRLEN)
    cb = _wrap_progress(progress)
    _check(_lib.edcl_fetch(_s(variant), cb, None, err, _ERRLEN), err)


class Context:
    """An OpenCL device with its compiled kernels.

    :param device: "P:D" indices or a substring of the platform or device
        name; None reads $EDCL_DEVICE, then picks the first GPU.
    :param profile: "auto", "cpu", "igpu", "dgpu" or "egpu".
    :param precision: "fp16" (key/value cache in half, the library
        default) or "fp32".
    :param progress: callable(fraction, stage) for long stages.
    :param log: callable(level, message) for library messages.
    :param metamonitor: also report progress to MetaMonitor.
    """

    def __init__(
        self,
        device=None,
        profile="auto",
        precision=None,
        verbose=0,
        progress=None,
        log=None,
        metamonitor=True,
    ):
        o = _CtxOptions()
        _lib.edcl_ctx_options_default(ctypes.byref(o))
        o.device = _s(device)
        o.profile = _parse(_lib.edcl_profile_parse, profile, "profile")
        if precision is not None:
            o.precision = _parse(_lib.edcl_precision_parse, precision, "precision")
        o.verbose = verbose
        o.metamonitor = 1 if metamonitor else 0
        # The callbacks must outlive the context: keep them on self.
        self._progress = _wrap_progress(progress)
        self._log = _log_fn() if log is None else _log_fn(lambda u, lv, m: log(lv, _dec(m)))
        o.progress = self._progress
        o.log = self._log
        err = ctypes.create_string_buffer(_ERRLEN)
        self._h = _lib.edcl_ctx_create(ctypes.byref(o), err, _ERRLEN)
        if not self._h:
            raise Error(_dec(err.value) or "Cannot create the OpenCL context.")
        self._models = []

    @property
    def device_name(self):
        return _dec(_lib.edcl_ctx_device_name(self._h))

    @property
    def platform_name(self):
        return _dec(_lib.edcl_ctx_platform_name(self._h))

    @property
    def profile(self):
        return _dec(_lib.edcl_profile_name(_lib.edcl_ctx_profile(self._h)))

    @property
    def profile_reason(self):
        return _dec(_lib.edcl_ctx_profile_reason(self._h))

    def load(self, model="RGB", weights="q8", max_context=0, download=True):
        """Load "RGB", "MS", "Methane_UHI" or a .edcl path.

        A missing variant is downloaded and converted on the first run
        unless ``download`` is False or EDCL_OFFLINE=1.
        """
        return Model(self, model, weights, max_context, download)

    def close(self):
        for m in self._models:
            m.close()
        self._models = []
        if self._h:
            _lib.edcl_ctx_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Model:
    """Weights resident on a context's device; see :meth:`Context.load`."""

    def __init__(self, ctx, model, weights="q8", max_context=0, download=True):
        o = _ModelOptions()
        _lib.edcl_model_options_default(ctypes.byref(o))
        o.weights = _parse(_lib.edcl_weights_parse, weights, "weights")
        o.max_context = max_context
        o.download = 1 if download else 0
        err = ctypes.create_string_buffer(_ERRLEN)
        self._h = _lib.edcl_model_load(ctx._h, _s(str(model)), ctypes.byref(o), err, _ERRLEN)
        if not self._h:
            raise Error(_dec(err.value) or "Cannot load model {}.".format(model))
        self._ctx = ctx
        self._sessions = []
        ctx._models.append(self)

    @property
    def info(self):
        """Dictionary of the model's variant, weights and sizes."""
        i = _ModelInfo()
        _lib.edcl_model_info(self._h, ctypes.byref(i))
        return {
            "variant": _dec(i.variant),
            "weights": _dec(i.weights),
            "vocab_size": i.vocab_size,
            "image_size": i.image_size,
            "tokens_per_tile": i.tokens_per_tile,
            "max_tiles": i.max_tiles,
            "device_bytes": i.device_bytes,
        }

    def session(self):
        """A chat session keeping history and key/value cache across turns."""
        return Session(self)

    def tokenize(self, text, add_bos=False):
        """Token ids of ``text`` (the HF slow tokenizer's split)."""
        n = _lib.edcl_tokenize(self._h, _s(text), 1 if add_bos else 0, None, 0)
        if n < 0:
            raise Error("Tokenisation failed.", n)
        ids = (ctypes.c_int * max(n, 1))()
        _lib.edcl_tokenize(self._h, _s(text), 1 if add_bos else 0, ids, n)
        return list(ids[:n])

    def detokenize(self, ids, skip_special=True):
        """Text of token ids, as the HF tokenizer's decode."""
        arr = (ctypes.c_int * max(len(ids), 1))(*ids)
        size = 64 + 32 * len(ids)
        while True:
            buf = ctypes.create_string_buffer(size)
            n = _lib.edcl_detokenize(self._h, arr, len(ids), 1 if skip_special else 0, buf, size)
            if n < 0:
                raise Error("Detokenisation failed.", n)
            if n < size:
                return _dec(buf.value)
            size = n + 1

    def close(self):
        for s in self._sessions:
            s.close()
        self._sessions = []
        if self._h:
            _lib.edcl_model_free(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _read_options(bands, norm, tiling, max_tiles, pool, uhi_resize, stretch):
    o = _ReadOptions()
    _lib.edcl_read_options_default(ctypes.byref(o))
    keep = None
    if bands is not None:
        bands = [int(b) for b in bands]
        keep = (ctypes.c_int * len(bands))(*bands)
        o.bands = ctypes.cast(keep, ctypes.POINTER(ctypes.c_int))
        o.nbands = len(bands)
    o.norm = _parse(_lib.edcl_norm_parse, norm, "normalisation")
    if tiling is not None:
        o.tiling = {"dynamic": 0, "single": 1}[tiling] if isinstance(tiling, str) else tiling
    if max_tiles is not None:
        o.max_tiles = max_tiles
    if pool is not None:
        o.pool = _parse(_lib.edcl_ms_pool_parse, pool, "MS pooling")
    o.uhi_resize = 1 if uhi_resize else 0
    if stretch is not None:
        if stretch == "none":
            o.stretch = 1
        elif stretch == "minmax":
            o.stretch = 2
        else:
            lo, hi = stretch
            o.stretch, o.stretch_lo, o.stretch_hi = 3, float(lo), float(hi)
    return o, keep


class Image:
    """A preprocessed image (tiles or band groups), ready for chat."""

    def __init__(self, handle):
        self._h = handle

    @classmethod
    def read(
        cls,
        path,
        bands=None,
        norm="auto",
        tiling="dynamic",
        max_tiles=None,
        pool=None,
        uhi_resize=False,
        stretch=None,
    ):
        """Read a GDAL raster.

        :param bands: 1-based band list (RGB default 1,2,3).
        :param norm: "auto", "imagenet", "s2_l2a", "s2_norm", "l8_norm",
            "rgbm_norm", "tree_norm" or "s1".
        :param stretch: None (auto), "none", "minmax" or (lo, hi)
            percentiles, for the 8-bit conversion of RGB input.
        """
        o, keep = _read_options(bands, norm, tiling, max_tiles, pool, uhi_resize, stretch)
        h = ctypes.c_void_p()
        err = ctypes.create_string_buffer(_ERRLEN)
        _check(_lib.edcl_image_read(_s(os.fspath(path)), ctypes.byref(o), ctypes.byref(h), err, _ERRLEN), err)
        del keep
        return cls(h.value)

    @classmethod
    def from_array(
        cls,
        array,
        layout="bsq",
        norm="auto",
        tiling="dynamic",
        max_tiles=None,
        pool=None,
        uhi_resize=False,
        stretch=None,
    ):
        """Wrap a numpy array of uint8, uint16, int16 or float32.

        :param layout: "bsq" for (bands, rows, cols), "bip" for
            (rows, cols, bands); a 2D array is one band.
        """
        a = np.asarray(array)
        types = {np.uint8: 0, np.uint16: 1, np.int16: 2, np.float32: 3}
        if a.dtype.type not in types:
            a = a.astype(np.float32)
        a = np.ascontiguousarray(a)
        if a.ndim == 2:
            a = a[None] if layout == "bsq" else a[..., None]
        if a.ndim != 3:
            raise Error("Expected a 2D or 3D array, got shape {}.".format(a.shape))
        lay = {"bsq": 0, "bip": 1}[layout]
        b, r, c = a.shape if lay == 0 else (a.shape[2], a.shape[0], a.shape[1])
        o, keep = _read_options(None, norm, tiling, max_tiles, pool, uhi_resize, stretch)
        h = ctypes.c_void_p()
        err = ctypes.create_string_buffer(_ERRLEN)
        _check(
            _lib.edcl_image_from_array(
                a.ctypes.data, b, r, c, lay, types[a.dtype.type],
                ctypes.byref(o), ctypes.byref(h), err, _ERRLEN,
            ),
            err,
        )
        del keep
        return cls(h.value)

    @property
    def shape(self):
        """(bands, rows, cols) of the source."""
        b, r, c = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        _lib.edcl_image_size(self._h, ctypes.byref(b), ctypes.byref(r), ctypes.byref(c))
        return b.value, r.value, c.value

    @property
    def tiles(self):
        """448 x 448 tiles (RGB) or band groups (MS)."""
        return _lib.edcl_image_tiles(self._h)

    @property
    def geotransform(self):
        """GDAL geotransform, or None when the image is not georeferenced."""
        gt = (ctypes.c_double * 6)()
        if _lib.edcl_image_geotransform(self._h, gt) < 0:
            return None
        return tuple(gt)

    @property
    def wkt(self):
        return _dec(_lib.edcl_image_wkt(self._h)) or None

    def pixels(self):
        """Copy of the model input, shape (tiles, 3, 448, 448) float32."""
        t, b = ctypes.c_int(), ctypes.c_int()
        p = _lib.edcl_image_pixels(self._h, ctypes.byref(t), ctypes.byref(b))
        if not p:
            raise Error("Image has no pixels.")
        n = t.value * b.value * 448 * 448
        return np.ctypeslib.as_array(p, shape=(n,)).reshape(t.value, b.value, 448, 448).copy()

    def close(self):
        if self._h:
            _lib.edcl_image_free(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Session:
    """A conversation; see :meth:`Model.session`."""

    def __init__(self, model):
        err = ctypes.create_string_buffer(_ERRLEN)
        self._h = _lib.edcl_session_create(model._h, err, _ERRLEN)
        if not self._h:
            raise Error(_dec(err.value) or "Cannot create a session.")
        self._model = model
        self._images = []
        model._sessions.append(self)

    def chat(
        self,
        images,
        question,
        max_new_tokens=100,
        min_new_tokens=1,
        num_beams=1,
        length_penalty=1.0,
        temperature=0.0,
        top_p=1.0,
        top_k=50,
        seed=0,
        box_scale=100.0,
        on_token=None,
        geojson=False,
    ):
        """Ask a question about ``images`` (a list of :class:`Image`).

        Images are given on the first turn; later turns pass ``[]``. The
        session keeps references to them. Returns the answer dictionary
        (answer, tokens, timings, device, profile, tiles, boxes), plus
        "geojson" when asked.

        :param on_token: callable(piece) called with each decoded piece.
        """
        imgs = list(images or [])
        self._images.extend(imgs)
        arr = (ctypes.c_void_p * max(len(imgs), 1))(*[i._h for i in imgs])
        o = _GenOptions()
        _lib.edcl_gen_options_default(ctypes.byref(o))
        o.max_new_tokens = max_new_tokens
        o.min_new_tokens = min_new_tokens
        o.num_beams = num_beams
        o.length_penalty = length_penalty
        o.temperature = temperature
        o.top_p = top_p
        o.top_k = top_k
        o.seed = seed
        o.box_scale = box_scale
        tok = _token_fn() if on_token is None else _token_fn(lambda u, p: on_token(_dec(p)))
        o.on_token = tok
        ans = ctypes.c_void_p()
        err = ctypes.create_string_buffer(_ERRLEN)
        _check(
            _lib.edcl_chat(self._h, arr, len(imgs), _s(question), ctypes.byref(o), ctypes.byref(ans), err, _ERRLEN),
            err,
        )
        try:
            out = json.loads(_dec(_lib.edcl_answer_json(ans)))
            if geojson:
                out["geojson"] = json.loads(_dec(_lib.edcl_answer_geojson(ans)))
        finally:
            _lib.edcl_answer_free(ans)
        return out

    def close(self):
        if self._h:
            _lib.edcl_session_free(self._h)
            self._h = None
        self._images = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
