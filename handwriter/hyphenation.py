"""Optional offline Russian hyphenation from macOS Core Foundation."""
import ctypes as ct
import re
import sys
from functools import lru_cache


class CFRange(ct.Structure):
    _fields_ = [("location", ct.c_long), ("length", ct.c_long)]


@lru_cache(maxsize=1)
def _foundation():
    if sys.platform != "darwin":
        return None
    try:
        cf = ct.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        signatures = {
            "CFStringCreateWithCString": (ct.c_void_p, ct.c_char_p, ct.c_uint32, ct.c_void_p),
            "CFLocaleCreate": (ct.c_void_p, ct.c_void_p, ct.c_void_p),
            "CFRelease": (ct.c_void_p, None),
            "CFStringIsHyphenationAvailableForLocale": (ct.c_void_p, ct.c_ubyte),
            "CFStringGetHyphenationLocationBeforeIndex": (
                ct.c_void_p, ct.c_long, CFRange, ct.c_ulong, ct.c_void_p, ct.c_void_p, ct.c_long
            ),
        }
        for name, types in signatures.items():
            function = getattr(cf, name)
            function.argtypes = types[:-1]
            function.restype = types[-1]
    except (OSError, AttributeError):
        return None
    return cf


@lru_cache(maxsize=2048)
def russian_breaks(word):
    # Restrict input to BMP letters, for which Python and CF offsets agree.
    if not re.fullmatch(r"[А-Яа-яЁё]{5,64}", word):
        return ()
    cf = _foundation()
    if cf is None:
        return ()
    language = cf.CFStringCreateWithCString(None, b"ru_RU", 0x08000100)
    if not language:
        return ()
    locale = cf.CFLocaleCreate(None, language)
    cf.CFRelease(language)
    if not locale:
        return ()
    try:
        if not cf.CFStringIsHyphenationAvailableForLocale(locale):
            return ()
        value = cf.CFStringCreateWithCString(None, word.encode("utf-8"), 0x08000100)
        if not value:
            return ()
        try:
            limit = CFRange(0, len(word))
            position = len(word) - 1
            breaks = []
            while position > 2:
                next_position = cf.CFStringGetHyphenationLocationBeforeIndex(
                    value, position, limit, 0, locale, None
                )
                if not 2 <= next_position < position:
                    break
                breaks.append(next_position)
                position = next_position
            return tuple(breaks)
        finally:
            cf.CFRelease(value)
    finally:
        cf.CFRelease(locale)
