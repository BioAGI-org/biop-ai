"""
Tests for BinaryCIF code in the PDB package.
"""

import sys
import unittest

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.PDB."
    ) from None

import support

from Bio.PDB import _bcif_helper
from Bio.PDB import MMCIFParser
from Bio.PDB.binary_cif import _decode
from Bio.PDB.binary_cif import _fixed_point_decoder
from Bio.PDB.binary_cif import _integer_packing_decoder
from Bio.PDB.binary_cif import _run_length_decoder
from Bio.PDB.binary_cif import BinaryCIFParser


class TestIntegerUnpack(unittest.TestCase):
    def test_output_too_small(self):
        for input_dtype, output_dtype in [
            (np.uint8, np.uint32),
            (np.uint16, np.uint32),
            (np.int8, np.int32),
            (np.int16, np.int32),
        ]:
            with self.subTest(input_dtype=input_dtype):
                packed = np.array([1, 2], dtype=input_dtype)
                unpacked = np.empty(1, dtype=output_dtype)
                with self.assertRaisesRegex(ValueError, "too small"):
                    _bcif_helper.integer_unpack(packed, unpacked)

    def test_output_too_large(self):
        for input_dtype, output_dtype in [
            (np.uint8, np.uint32),
            (np.uint16, np.uint32),
            (np.int8, np.int32),
            (np.int16, np.int32),
        ]:
            with self.subTest(input_dtype=input_dtype):
                packed = np.array([1, 2], dtype=input_dtype)
                unpacked = np.empty(3, dtype=output_dtype)
                with self.assertRaisesRegex(ValueError, "too large"):
                    _bcif_helper.integer_unpack(packed, unpacked)

    def test_wrong_src_size(self):
        for src_size, message in [(1, "too small"), (3, "too large")]:
            column = {
                "data": {
                    "data": np.array([1, 2], dtype=np.uint8),
                    "encoding": [
                        {
                            "kind": "IntegerPacking",
                            "byteCount": 1,
                            "srcSize": src_size,
                            "isUnsigned": True,
                        }
                    ],
                }
            }
            with self.subTest(src_size=src_size):
                with self.assertRaisesRegex(ValueError, message):
                    _integer_packing_decoder(column)

    def test_truncated_packed_integer(self):
        for input_dtype, output_dtype, sentinel in [
            (np.uint8, np.uint32, np.iinfo(np.uint8).max),
            (np.uint16, np.uint32, np.iinfo(np.uint16).max),
            (np.int8, np.int32, np.iinfo(np.int8).min),
            (np.int8, np.int32, np.iinfo(np.int8).max),
            (np.int16, np.int32, np.iinfo(np.int16).min),
            (np.int16, np.int32, np.iinfo(np.int16).max),
        ]:
            with self.subTest(input_dtype=input_dtype, sentinel=sentinel):
                packed = np.array([sentinel], dtype=input_dtype)
                unpacked = np.empty(1, dtype=output_dtype)
                with self.assertRaisesRegex(ValueError, "truncated"):
                    _bcif_helper.integer_unpack(packed, unpacked)

    def test_output_format(self):
        packed = np.array([1], dtype=np.uint8)
        for output_dtype in [np.uint16, np.int32]:
            with self.subTest(output_dtype=output_dtype):
                unpacked = np.empty(1, dtype=output_dtype)
                with self.assertRaisesRegex(ValueError, "32-bit unsigned"):
                    _bcif_helper.integer_unpack(packed, unpacked)

    def test_error_return(self):
        packed = np.array([[1]], dtype=np.uint8)
        unpacked = np.empty(1, dtype=np.uint32)
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            _bcif_helper.integer_unpack(packed, unpacked)

    def test_byte_swapped_buffers_rejected(self):
        """Test that a buffer in the wrong byte order is refused.

        integer_unpack reads and writes through native-width pointers and
        pays no attention to the declared byte order, so a byte swapped
        buffer would decode to the wrong values. Refusing it means a
        big-endian machine gets an error rather than wrong coordinates.
        """
        swapped = ">" if sys.byteorder == "little" else "<"
        with self.subTest("input"):
            packed = np.array([1, 2], dtype=f"{swapped}u2")
            unpacked = np.empty(2, dtype=np.uint32)
            with self.assertRaisesRegex(ValueError, "native byte order"):
                _bcif_helper.integer_unpack(packed, unpacked)
        with self.subTest("output"):
            packed = np.array([1, 2], dtype=np.uint8)
            unpacked = np.empty(2, dtype=f"{swapped}u4")
            with self.assertRaisesRegex(ValueError, "native byte order"):
                _bcif_helper.integer_unpack(packed, unpacked)

    def test_explicit_native_byte_order_accepted(self):
        """Test that an explicitly native-tagged buffer is not refused.

        NumPy reports "=u2" as a format string carrying a byte order
        character, so parsing only the first character would reject it.
        """
        packed = np.array([1, 2], dtype="=u2")
        unpacked = np.empty(2, dtype=np.uint32)
        _bcif_helper.integer_unpack(packed, unpacked)
        self.assertEqual(unpacked.tolist(), [1, 2])

    def test_decoder_converts_byte_order(self):
        """Test that the decoder hands the helper a native buffer.

        The packed data is little-endian on disk, so on a big-endian machine
        it reaches the decoder byte swapped. On a little-endian machine this
        exercises the no-op path and only checks the conversion is harmless.
        """
        swapped = ">" if sys.byteorder == "little" else "<"
        column = {
            "data": {
                "data": np.array([1, 2], dtype=f"{swapped}u1"),
                "encoding": [
                    {
                        "kind": "IntegerPacking",
                        "byteCount": 1,
                        "srcSize": 2,
                        "isUnsigned": True,
                    }
                ],
            }
        }
        _integer_packing_decoder(column)
        self.assertEqual(column["data"]["data"].tolist(), [1, 2])
        self.assertEqual(
            column["data"]["data"].dtype.byteorder in ("=", "|"),
            True,
            "decoded output should be in native byte order",
        )

    def test_first_not_buffer(self):
        out_arr = np.zeros(10, dtype=int)
        with self.assertRaises(TypeError):
            _bcif_helper.integer_unpack(3, out_arr)

    def test_second_not_buffer(self):
        in_arr = np.zeros(10, dtype=int)
        with self.assertRaises(TypeError):
            _bcif_helper.integer_unpack(in_arr, 3)

    def test_second_not_writable(self):
        in_arr = np.zeros(10, dtype=int)
        with self.assertRaises(BufferError):
            _bcif_helper.integer_unpack(in_arr, b"aaaaaaaaa")

    def test_first_not_1D(self):
        in_arr = np.zeros((2, 5), dtype=int)
        out_arr = np.zeros(10, dtype=int)
        with self.assertRaisesRegex(
            ValueError, "First argument should be one-dimensional"
        ):
            _bcif_helper.integer_unpack(in_arr, out_arr)

    def test_second_not_1D(self):
        in_arr = np.zeros(10, dtype=int)
        out_arr = np.zeros((2, 5), dtype=int)
        with self.assertRaisesRegex(
            ValueError, "Second argument should be one-dimensional"
        ):
            _bcif_helper.integer_unpack(in_arr, out_arr)

    def test_first_has_wrong_type(self):
        in_arr = np.zeros(10, dtype=float)
        out_arr = np.zeros(10, dtype=int)
        with self.assertRaisesRegex(ValueError, "Unexpected input buffer format: d"):
            _bcif_helper.integer_unpack(in_arr, out_arr)

    def test_output_not_int32(self):
        out_arr = np.zeros(10, dtype=np.uint32)
        for in_dtype in (np.int8, np.int16):
            in_arr = np.zeros(10, dtype=in_dtype)
            with self.assertRaisesRegex(
                ValueError, "Output buffer should contain 32-bit signed integers."
            ):
                _bcif_helper.integer_unpack(in_arr, out_arr)

    def test_output_not_uint32(self):
        out_arr = np.zeros(10, dtype=np.int32)
        for in_dtype in (np.uint8, np.uint16):
            in_arr = np.zeros(10, dtype=in_dtype)
            with self.assertRaisesRegex(
                ValueError, "Output buffer should contain 32-bit unsigned integers."
            ):
                _bcif_helper.integer_unpack(in_arr, out_arr)

    # Helper functions for the overflow/underflow exceptions

    def too_much_space(self):
        re_text = "Output buffer is too large."
        return self.assertRaisesRegex(ValueError, re_text)

    def not_enough_space(self):
        re_text = "Output buffer is too small."
        return self.assertRaisesRegex(ValueError, re_text)

    # "B" - unsigned bytes

    def test_unsigned_byte(self):
        in_arr = b"\x00\xff\xff\xff\xff\xff\xffc\x01\x01\x02\x01\x03\x01\x04\x0c\x05u"
        out_arr = np.zeros(12, np.uint32)
        _bcif_helper.integer_unpack(in_arr, out_arr)
        self.assertEqual(list(out_arr), [0, 1629, 1, 1, 2, 1, 3, 1, 4, 12, 5, 117])

    def test_unsigned_byte_output_too_small(self):
        in_arr = b"\x00\xff\xff\xff\xff\xff\xffc\x01\x01\x02\x01\x03\x01\x04\x0c\x05u"
        out_arr = np.zeros(11, np.uint32)
        with self.not_enough_space():
            _bcif_helper.integer_unpack(in_arr, out_arr)

    def test_unsigned_byte_output_too_large(self):
        in_arr = b"\x00\xff\xff\xff\xff\xff\xffc\x01\x01\x02\x01\x03\x01\x04\x0c\x05u"
        out_arr = np.zeros(13, np.uint32)
        with self.too_much_space():
            _bcif_helper.integer_unpack(in_arr, out_arr)

    # "b" - signed bytes

    def test_signed_byte(self):
        in_arr = np.array([3, 9, 127, 100, -3, -128, -10, 5, 3], np.int8)
        out_arr = np.zeros(7, np.int32)
        _bcif_helper.integer_unpack(in_arr, out_arr)
        self.assertEqual(list(out_arr), [3, 9, 227, -3, -138, 5, 3])

    def test_signed_byte_output_too_small(self):
        in_arr = np.array([3, 9, 127, 100, -3, -128, -10, 5, 3], np.int8)
        out_arr = np.zeros(6, np.int32)
        with self.not_enough_space():
            _bcif_helper.integer_unpack(in_arr, out_arr)

    def test_signed_byte_output_too_large(self):
        in_arr = np.array([3, 9, 127, 100, -3, -128, -10, 5, 3], np.int8)
        out_arr = np.zeros(8, np.int32)
        with self.too_much_space():
            _bcif_helper.integer_unpack(in_arr, out_arr)

    # "H" - unsigned short

    def test_unsigned_short(self):
        in_arr = np.array([0, 9, 65535, 100, 3, 65534, 5, 65535, 3], np.uint16)
        out_arr = np.zeros(7, np.uint32)
        _bcif_helper.integer_unpack(in_arr, out_arr)
        self.assertEqual(list(out_arr), [0, 9, 65635, 3, 65534, 5, 65538])

    def test_unsigned_short_output_too_small(self):
        in_arr = np.array([0, 9, 65535, 100, 3, 65534, 5, 65535, 3], np.uint16)
        out_arr = np.zeros(6, np.uint32)
        with self.not_enough_space():
            _bcif_helper.integer_unpack(in_arr, out_arr)

    def test_unsigned_short_output_too_large(self):
        in_arr = np.array([0, 9, 65535, 100, 3, 65534, 5, 65535, 3], np.uint16)
        out_arr = np.zeros(8, np.uint32)
        with self.too_much_space():
            _bcif_helper.integer_unpack(in_arr, out_arr)

    # "h" - signed short

    def test_signed_short(self):
        in_arr = np.array([3, 0, 32767, 3, -3, -32768, -10, 5, 3], np.int16)
        out_arr = np.zeros(7, np.int32)
        _bcif_helper.integer_unpack(in_arr, out_arr)
        self.assertEqual(list(out_arr), [3, 0, 32770, -3, -32778, 5, 3])

    def test_signed_short_output_too_small(self):
        in_arr = np.array([3, 0, 32767, 3, -3, -32768, -10, 5, 3], np.int16)
        out_arr = np.zeros(6, np.int32)
        with self.not_enough_space():
            _bcif_helper.integer_unpack(in_arr, out_arr)

    def test_signed_short_output_too_large(self):
        in_arr = np.array([3, 0, 32767, 3, -3, -32768, -10, 5, 3], np.int16)
        out_arr = np.zeros(8, np.int32)
        with self.too_much_space():
            _bcif_helper.integer_unpack(in_arr, out_arr)


class TestNumericDecoders(unittest.TestCase):
    """Decode numeric columns through their on-disk encoding chains."""

    @staticmethod
    def column(values, encoding):
        return {
            "data": {
                "data": np.array(values, dtype="<i4").tobytes(),
                "encoding": [encoding, {"kind": "ByteArray", "type": 3}],
            }
        }

    def test_interval_quantization(self):
        for src_type, dtype in ((32, np.float32), (33, np.float64)):
            with self.subTest(src_type=src_type):
                column = self.column(
                    [0, 1, 2],
                    {
                        "kind": "IntervalQuantization",
                        "min": 1,
                        "max": 2,
                        "numSteps": 3,
                        "srcType": src_type,
                    },
                )
                decoded = _decode(column)
                np.testing.assert_array_equal(decoded, [1, 1.5, 2])
                self.assertEqual(decoded.dtype, dtype)

    def test_delta_byte_array(self):
        for origin in (0, 10, -10):
            with self.subTest(origin=origin):
                column = self.column(
                    [0, 1, 2, -1],
                    {"kind": "Delta", "origin": origin, "srcType": 3},
                )
                decoded = _decode(column)
                np.testing.assert_array_equal(decoded, np.array([0, 1, 3, 2]) + origin)
                self.assertEqual(decoded.dtype, np.dtype("<i4"))


class TestMalformedEncodings(unittest.TestCase):
    """Encodings that disagree with their data raise ValueError, not assert."""

    @staticmethod
    def column(data, **encoding):
        return {"data": {"data": data, "encoding": [encoding]}}

    def test_integer_packing_byte_count(self):
        column = self.column(
            np.array([1, 2], dtype=np.uint16),
            kind="IntegerPacking",
            byteCount=1,
            srcSize=2,
            isUnsigned=True,
        )
        with self.assertRaisesRegex(ValueError, "byteCount is 1"):
            _integer_packing_decoder(column)

    def test_integer_packing_signedness(self):
        column = self.column(
            np.array([1, 2], dtype=np.int8),
            kind="IntegerPacking",
            byteCount=1,
            srcSize=2,
            isUnsigned=True,
        )
        with self.assertRaisesRegex(ValueError, "isUnsigned is True"):
            _integer_packing_decoder(column)

    def test_run_length_src_size(self):
        column = self.column(
            np.array([7, 3], dtype=np.int32), kind="RunLength", srcType=3, srcSize=4
        )
        with self.assertRaisesRegex(ValueError, "gave 3 values, but srcSize is 4"):
            _run_length_decoder(column)

    def test_fixed_point_data_type(self):
        column = self.column(
            np.array([1, 2], dtype=np.int8), kind="FixedPoint", srcType=32, factor=10
        )
        with self.assertRaisesRegex(ValueError, "Expected 32-bit integers"):
            _fixed_point_decoder(column)


class TestStringArrayDecoder(unittest.TestCase):
    """A lookup of -1 in a StringArray column is a null value, not an index."""

    @staticmethod
    def column(lookups, strings):
        offsets = np.cumsum([0] + [len(s) for s in strings]).astype(np.int32)
        return {
            "data": {
                "data": np.array(lookups, dtype=np.int32),
                "encoding": [
                    {
                        "kind": "StringArray",
                        "dataEncoding": [],
                        "stringData": "".join(strings),
                        "offsetEncoding": [],
                        "offsets": offsets,
                    }
                ],
            }
        }

    def test_null_among_strings(self):
        """Test that a null is None, not the last string in the table."""
        column = self.column([0, -1, 1, -1], ["A", "B"])
        self.assertEqual(list(_decode(column)), ["A", None, "B", None])

    def test_all_null(self):
        """Test a column with no strings at all, which used to raise IndexError."""
        column = self.column([-1, -1, -1], [])
        self.assertEqual(list(_decode(column)), [None, None, None])


class TestBinaryCIFParser(unittest.TestCase):
    def test_get_structure(self):
        mmcif_parser = MMCIFParser(auth_chains=False)
        bcif_parser = BinaryCIFParser()

        # 1E6G is a current RCSB file whose label_alt_id and pdbx_PDB_ins_code
        # columns are entirely null, which the decoder used to reject.
        for entry in ["1GBT", "6WG6", "3JQH", "1E6G"]:
            mmcif_structure = mmcif_parser.get_structure(
                entry, support.DATA / "PDB" / f"{entry}.cif"
            )
            # get_structure calls source.endswith(), so pass a str, not a Path.
            bcif_structure = bcif_parser.get_structure(
                entry, str(support.DATA / "PDB" / f"{entry.lower()}.bcif.gz")
            )
            self.assertTrue(
                mmcif_structure.strictly_equals(
                    bcif_structure, compare_coordinates=True
                )
            )


if __name__ == "__main__":
    unittest.main()
