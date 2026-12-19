package com.liveswap.ai.ai

import android.util.Half
import android.util.Log
import java.io.BufferedInputStream
import java.io.EOFException
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pure-Kotlin streaming ONNX Protobuf reader that extracts the 512x512 `emap` embedding
 * projection matrix directly from `inswapper_128_fp16.onnx` or `inswapper_128.onnx`
 * using < 4 MB RAM, then caches it as a 1 MB binary file (`emap.bin`).
 */
object OnnxEmapExtractor {

    private const val TAG = "OnnxEmapExtractor"
    const val EMAP_DIM = 512
    const val EMAP_ELEMENT_COUNT = EMAP_DIM * EMAP_DIM // 262,144
    const val EMAP_BYTE_SIZE = EMAP_ELEMENT_COUNT * 4   // 1,048,576 bytes (1 MB)

    private const val ONNX_DTYPE_FLOAT32 = 1
    private const val ONNX_DTYPE_FLOAT16 = 10

    private const val WIRE_VARINT = 0
    private const val WIRE_64BIT = 1
    private const val WIRE_LENGTH_DELIMITED = 2
    private const val WIRE_32BIT = 5

    fun loadOrExtract(onnxFile: File, cacheFile: File): FloatArray {
        if (cacheFile.exists() && cacheFile.length() == EMAP_BYTE_SIZE.toLong()) {
            val cached = readEmapBin(cacheFile)
            if (cached != null) {
                Log.i(TAG, "Loaded cached emap.bin (${EMAP_DIM}x${EMAP_DIM})")
                return cached
            }
        }

        Log.i(TAG, "Streaming ${onnxFile.name} to extract 512x512 emap initializer...")
        val extracted = extractFromOnnxFile(onnxFile)
            ?: throw IllegalStateException(
                "Không tìm thấy ma trận emap (512x512) trong file ${onnxFile.name}. " +
                    "Hãy kiểm tra lại file inswapper_128_fp16.onnx / inswapper_128.onnx hợp lệ."
            )

        writeEmapBin(cacheFile, extracted)
        Log.i(TAG, "Extracted and cached emap.bin successfully")
        return extracted
    }

    fun readEmapBin(file: File): FloatArray? {
        if (!file.exists() || file.length() != EMAP_BYTE_SIZE.toLong()) return null
        return try {
            val bytes = file.readBytes()
            val out = FloatArray(EMAP_ELEMENT_COUNT)
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out)
            out
        } catch (e: Exception) {
            Log.w(TAG, "Failed reading cached emap.bin", e)
            null
        }
    }

    private fun writeEmapBin(file: File, data: FloatArray) {
        val bb = ByteBuffer.allocate(EMAP_BYTE_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        bb.asFloatBuffer().put(data)
        FileOutputStream(file).use { fos -> fos.write(bb.array()) }
    }

    private fun extractFromOnnxFile(onnxFile: File): FloatArray? {
        BufferedInputStream(FileInputStream(onnxFile), 256 * 1024).use { stream ->
            val reader = ProtoStreamReader(stream)
            while (!reader.isEof()) {
                val tag = reader.readTagOrEof() ?: break
                val fieldNumber = tag ushr 3
                val wireType = tag and 0x07

                if (fieldNumber == 7 && wireType == WIRE_LENGTH_DELIMITED) {
                    val graphLength = reader.readVarintLong()
                    val result = scanGraphForEmap(reader, graphLength)
                    if (result != null) return result
                } else {
                    reader.skipField(wireType)
                }
            }
        }
        return null
    }

    private fun scanGraphForEmap(reader: ProtoStreamReader, graphLength: Long): FloatArray? {
        val graphEndPos = reader.bytesRead + graphLength
        var candidateEmap: FloatArray? = null

        while (reader.bytesRead < graphEndPos) {
            val tag = reader.readTagOrEof() ?: break
            val fieldNumber = tag ushr 3
            val wireType = tag and 0x07

            if (fieldNumber == 5 && wireType == WIRE_LENGTH_DELIMITED) {
                val tensorLen = reader.readVarintLong()
                if (tensorLen in 500_000L..2_100_000L) {
                    val parsed = parseTensorIfEmap(reader, tensorLen)
                    if (parsed != null) candidateEmap = parsed
                } else {
                    reader.skipExact(tensorLen)
                }
            } else {
                reader.skipField(wireType)
            }
        }

        if (reader.bytesRead < graphEndPos) {
            reader.skipExact(graphEndPos - reader.bytesRead)
        }
        return candidateEmap
    }

    private fun parseTensorIfEmap(reader: ProtoStreamReader, tensorLength: Long): FloatArray? {
        val tensorEndPos = reader.bytesRead + tensorLength
        val dims = mutableListOf<Long>()
        var dataType = ONNX_DTYPE_FLOAT32
        var rawBytes: ByteArray? = null
        var floatData: FloatArray? = null
        var int32HalfData: ShortArray? = null

        while (reader.bytesRead < tensorEndPos) {
            val tag = reader.readTagOrEof() ?: break
            val fieldNumber = tag ushr 3
            val wireType = tag and 0x07

            when (fieldNumber) {
                1 -> {
                    if (wireType == WIRE_VARINT) {
                        dims.add(reader.readVarintLong())
                    } else if (wireType == WIRE_LENGTH_DELIMITED) {
                        val packedLen = reader.readVarintLong()
                        val endPacked = reader.bytesRead + packedLen
                        while (reader.bytesRead < endPacked) {
                            dims.add(reader.readVarintLong())
                        }
                    } else {
                        reader.skipField(wireType)
                    }
                }
                2 -> {
                    if (wireType == WIRE_VARINT) {
                        dataType = reader.readVarintLong().toInt()
                    } else {
                        reader.skipField(wireType)
                    }
                }
                4 -> {
                    if (wireType == WIRE_LENGTH_DELIMITED) {
                        val byteLen = reader.readVarintLong().toInt()
                        if (byteLen == EMAP_BYTE_SIZE) {
                            val bytes = reader.readExactBytes(byteLen)
                            val floats = FloatArray(EMAP_ELEMENT_COUNT)
                            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(floats)
                            floatData = floats
                        } else {
                            reader.skipExact(byteLen.toLong())
                        }
                    } else {
                        reader.skipField(wireType)
                    }
                }
                5 -> {
                    if (wireType == WIRE_LENGTH_DELIMITED && dataType == ONNX_DTYPE_FLOAT16) {
                        val packedLen = reader.readVarintLong()
                        val endPacked = reader.bytesRead + packedLen
                        val shorts = ArrayList<Short>(EMAP_ELEMENT_COUNT)
                        while (reader.bytesRead < endPacked) {
                            shorts.add(reader.readVarintLong().toInt().toShort())
                        }
                        if (shorts.size == EMAP_ELEMENT_COUNT) {
                            int32HalfData = shorts.toShortArray()
                        }
                    } else {
                        reader.skipField(wireType)
                    }
                }
                9 -> {
                    if (wireType == WIRE_LENGTH_DELIMITED) {
                        val byteLen = reader.readVarintLong().toInt()
                        if (byteLen == EMAP_BYTE_SIZE || byteLen == EMAP_ELEMENT_COUNT * 2) {
                            rawBytes = reader.readExactBytes(byteLen)
                        } else {
                            reader.skipExact(byteLen.toLong())
                        }
                    } else {
                        reader.skipField(wireType)
                    }
                }
                else -> reader.skipField(wireType)
            }
        }

        if (reader.bytesRead < tensorEndPos) {
            reader.skipExact(tensorEndPos - reader.bytesRead)
        }

        val isEmapShape = dims.size == 2 && dims[0] == EMAP_DIM.toLong() && dims[1] == EMAP_DIM.toLong()
        if (!isEmapShape) return null

        if (floatData != null) return floatData
        if (int32HalfData != null) {
            return FloatArray(EMAP_ELEMENT_COUNT) { i -> Half.toFloat(int32HalfData[i]) }
        }

        val bytes = rawBytes ?: return null
        return when {
            dataType == ONNX_DTYPE_FLOAT32 && bytes.size == EMAP_BYTE_SIZE -> {
                val out = FloatArray(EMAP_ELEMENT_COUNT)
                ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out)
                out
            }
            dataType == ONNX_DTYPE_FLOAT16 && bytes.size == EMAP_ELEMENT_COUNT * 2 -> {
                val sb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                FloatArray(EMAP_ELEMENT_COUNT) { Half.toFloat(sb.get()) }
            }
            else -> null
        }
    }

    private class ProtoStreamReader(private val input: InputStream) {
        var bytesRead: Long = 0L
            private set
        private var eofReached = false

        fun isEof(): Boolean = eofReached

        fun readTagOrEof(): Int? {
            val first = input.read()
            if (first == -1) {
                eofReached = true
                return null
            }
            bytesRead++
            if ((first and 0x80) == 0) return first
            var result = first and 0x7F
            var shift = 7
            while (shift < 35) {
                val b = readByte()
                result = result or ((b and 0x7F) shl shift)
                if ((b and 0x80) == 0) return result
                shift += 7
            }
            throw IllegalStateException("Malformed protobuf tag varint")
        }

        fun readVarintLong(): Long {
            var result = 0L
            var shift = 0
            while (shift < 64) {
                val b = readByte()
                result = result or ((b and 0x7F).toLong() shl shift)
                if ((b and 0x80) == 0) return result
                shift += 7
            }
            throw IllegalStateException("Malformed protobuf varint64")
        }

        fun skipField(wireType: Int) {
            when (wireType) {
                WIRE_VARINT -> readVarintLong()
                WIRE_64BIT -> skipExact(8L)
                WIRE_LENGTH_DELIMITED -> skipExact(readVarintLong())
                WIRE_32BIT -> skipExact(4L)
                else -> throw IllegalStateException("Unsupported protobuf wire type: $wireType")
            }
        }

        fun skipExact(count: Long) {
            var remaining = count
            val discard = ByteArray(8192)
            while (remaining > 0L) {
                val skipped = input.skip(remaining)
                if (skipped > 0L) {
                    remaining -= skipped
                    bytesRead += skipped
                } else {
                    val toRead = minOf(remaining, discard.size.toLong()).toInt()
                    val n = input.read(discard, 0, toRead)
                    if (n == -1) throw EOFException("Unexpected EOF while skipping $remaining bytes")
                    remaining -= n
                    bytesRead += n
                }
            }
        }

        fun readExactBytes(length: Int): ByteArray {
            val buf = ByteArray(length)
            var offset = 0
            while (offset < length) {
                val n = input.read(buf, offset, length - offset)
                if (n == -1) throw EOFException("Unexpected EOF reading $length bytes")
                offset += n
                bytesRead += n
            }
            return buf
        }

        private fun readByte(): Int {
            val b = input.read()
            if (b == -1) throw EOFException("Unexpected EOF")
            bytesRead++
            return b
        }
    }
}
