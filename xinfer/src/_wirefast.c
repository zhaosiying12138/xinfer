/* _wirefast.c -- GIL-releasing wire decode and frame buffer helpers.
 *
 * Platform scope: Cross-platform CPU host extension (both CUDA and Ascend).
 *
 * Rationale:
 * Standard library calls such as base64.b64decode, bytes(buffer), and
 * np.require's read-only frame copy execute while holding the Python GIL,
 * which serializes multi-camera view-pool threads against request preparation
 * and engine threads when image_preprocess_device="gpu".
 *
 * These helpers perform the exact same canonical Base64 decoding and simple
 * buffer copies under Py_BEGIN_ALLOW_THREADS.  Any non-canonical input returns
 * None so the caller falls back transparently to the Python/stdlib path.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>

static unsigned char b64_value[256];

static void b64_init(void) {
    memset(b64_value, 0xFF, sizeof(b64_value));
    for (int i = 0; i < 26; i++) { b64_value['A' + i] = (unsigned char)i; }
    for (int i = 0; i < 26; i++) { b64_value['a' + i] = (unsigned char)(26 + i); }
    for (int i = 0; i < 10; i++) { b64_value['0' + i] = (unsigned char)(52 + i); }
    b64_value['+'] = 62;
    b64_value['/'] = 63;
}

/* b64decode(text) -> bytes | None: canonical standard Base64 only.
 *
 * Declines (returns None) for any non-canonical shape: length not a multiple of 4,
 * alphabet characters outside the strict set, padding anywhere except the end, or
 * non-ASCII input.  The caller then falls back to base64.b64decode.
 */
static PyObject *wirefast_b64decode(PyObject *self, PyObject *arg) {
    (void)self;
    if (PyUnicode_Check(arg)) {
        Py_ssize_t n = 0;
        const char *s = PyUnicode_AsUTF8AndSize(arg, &n);
        if (s == NULL) return NULL;
        Py_ssize_t pad = 0;
        int ok = (n % 4 == 0);
        if (ok && n >= 1 && s[n - 1] == '=') pad++;
        if (ok && n >= 2 && s[n - 2] == '=') pad++;
        for (Py_ssize_t i = 0; ok && i < n - pad; i++) {
            unsigned char c = (unsigned char)s[i];
            if (c >= 128 || b64_value[c] == 0xFF) ok = 0;
        }
        if (ok) {
            Py_ssize_t quads = n / 4;
            Py_ssize_t out_len = 3 * quads - pad;
            if (out_len < 0) out_len = 0;
            PyObject *out = PyBytes_FromStringAndSize(NULL, out_len);
            if (out == NULL) return NULL;
            if (out_len > 0) {
                unsigned char *dst = (unsigned char *)PyBytes_AS_STRING(out);
                const unsigned char *src = (const unsigned char *)s;
                Py_BEGIN_ALLOW_THREADS
                for (Py_ssize_t q = 0; q < quads; q++) {
                    const unsigned char *p = src + 4 * q;
                    unsigned trip = ((unsigned)b64_value[p[0]] << 18)
                                  | ((unsigned)b64_value[p[1]] << 12)
                                  | ((unsigned)b64_value[p[2]] << 6)
                                  |  (unsigned)b64_value[p[3]];
                    if (q + 1 == quads) {
                        dst[0] = (unsigned char)(trip >> 16);
                        if (pad != 2) dst[1] = (unsigned char)(trip >> 8);
                        if (pad == 0) dst[2] = (unsigned char)trip;
                    } else {
                        dst[0] = (unsigned char)(trip >> 16);
                        dst[1] = (unsigned char)(trip >> 8);
                        dst[2] = (unsigned char)trip;
                    }
                    dst += 3;
                }
                Py_END_ALLOW_THREADS
            }
            return out;
        }
    }
    Py_RETURN_NONE;
}

/* to_bytearray(buffer) -> bytearray | None: one GIL-released copy of any simple buffer.
 *
 * bytes, bytearray, memoryview, and C-contiguous arrays provide a PyBUF_SIMPLE
 * buffer; copying under Py_BEGIN_ALLOW_THREADS lets concurrent Python threads
 * progress during multi-megabyte camera frame copies.
 */
static PyObject *wirefast_to_bytearray(PyObject *self, PyObject *arg) {
    Py_buffer view;
    (void)self;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) == 0) {
        Py_ssize_t n = view.len;
        PyObject *out = PyByteArray_FromStringAndSize(NULL, n < 0 ? 0 : n);
        if (out != NULL) {
            char *dst = PyByteArray_AS_STRING(out);
            Py_BEGIN_ALLOW_THREADS
            if (n > 0) memcpy(dst, view.buf, (size_t)n);
            Py_END_ALLOW_THREADS
        }
        PyBuffer_Release(&view);
        return out;
    }
    PyErr_Clear();
    Py_RETURN_NONE;
}

static PyMethodDef wirefast_methods[] = {
    {"b64decode", wirefast_b64decode, METH_O,
     "b64decode(text: str) -> bytes | None -- canonical Base64 decoded with the GIL released."},
    {"to_bytearray", wirefast_to_bytearray, METH_O,
     "to_bytearray(buffer) -> bytearray | None -- one GIL-released copy of a simple buffer."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef wirefast_module = {
    PyModuleDef_HEAD_INIT,
    "_wirefast",
    "Cross-platform GIL-releasing wire decode helpers (canonical inputs only; None = stdlib fallback).",
    -1,
    wirefast_methods,
};

PyMODINIT_FUNC PyInit__wirefast(void) {
    b64_init();
    return PyModule_Create(&wirefast_module);
}
