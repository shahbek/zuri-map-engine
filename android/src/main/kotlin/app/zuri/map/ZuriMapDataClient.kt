package app.zuri.map

import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.security.MessageDigest

data class ZuriMapDataFile(
    val dir: String,
    val file: String,
    val bytes: Long,
    val sha256: String
)

data class ZuriMapDataCatalog(
    val revision: Int,
    val publishedAt: Double,
    val files: List<ZuriMapDataFile>
) {
    val totalBytes: Long get() = files.sumOf { it.bytes }
}

data class ZuriMapDataPack(
    val region: String,
    val revision: Int,
    val publishedAt: Double,
    val fileCount: Int,
    val totalBytes: Long
) {
    val isPublished: Boolean get() = revision > 0 && fileCount > 0
}

/**
 * Android client for Zuri's shared hosted map-data packs (city overview, globe, terrain,
 * recipe tiles, landmarks and pre-baked scenery). Verifies SHA-256 digests and installs
 * pack files atomically into the target cache directory.
 */
class ZuriMapDataClient(
    private val baseUrl: String = DEFAULT_BASE_URL
) {
    companion object {
        const val DEFAULT_BASE_URL = "https://passenger-app-full-build-specification-p-backend.rork.app"

        const val PACK_DAR_CITY = "dar-city"
        const val PACK_DAR_GLOBE = "dar-globe"
        const val PACK_DAR_TERRAIN = "dar-terrain"
        const val PACK_DAR_RECIPES = "dar-recipes"
        const val PACK_DAR_LANDMARKS = "dar-landmarks"
        const val PACK_DAR_SKILL_TILES = "dar-skill-tiles"
        const val PACK_SKILL_TILES = "skill-tiles"
    }

    @Throws(IOException::class)
    fun listPacks(): List<ZuriMapDataPack> {
        val text = httpGetBytes("${baseUrl.trimEnd('/')}/map-data/packs").toString(Charsets.UTF_8)
        val arr = JSONObject(text).getJSONArray("packs")
        return buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                add(
                    ZuriMapDataPack(
                        region = o.getString("region"),
                        revision = o.getInt("revision"),
                        publishedAt = o.optDouble("publishedAt", 0.0),
                        fileCount = o.optInt("fileCount", 0),
                        totalBytes = o.optLong("totalBytes", 0L)
                    )
                )
            }
        }
    }

    @Throws(IOException::class)
    fun fetchCatalog(region: String): ZuriMapDataCatalog {
        val url = "${baseUrl.trimEnd('/')}/scenery/catalog?region=${enc(region)}"
        val root = JSONObject(httpGetBytes(url).toString(Charsets.UTF_8))
        val revision = root.optInt("revision", 0)
        val publishedAt = root.optDouble("publishedAt", 0.0)
        val arr = root.optJSONArray("files") ?: throw IOException("Catalog unavailable for $region")
        val files = buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                add(
                    ZuriMapDataFile(
                        dir = o.getString("d"),
                        file = o.getString("f"),
                        bytes = o.getLong("b"),
                        sha256 = o.getString("s")
                    )
                )
            }
        }
        if (revision <= 0 || files.isEmpty()) {
            throw IOException("Pack $region is not published yet")
        }
        return ZuriMapDataCatalog(revision, publishedAt, files)
    }

    @Throws(IOException::class)
    fun fetchFile(region: String, entry: ZuriMapDataFile): ByteArray {
        requireSafeName(entry.dir)
        requireSafeName(entry.file)
        val url = "${baseUrl.trimEnd('/')}/scenery/file?region=${enc(region)}&d=${enc(entry.dir)}&f=${enc(entry.file)}&s=${enc(entry.sha256)}"
        val bytes = httpGetBytes(url)
        if (bytes.size.toLong() != entry.bytes || sha256Hex(bytes) != entry.sha256) {
            throw IOException("SHA-256 verification failed for ${entry.dir}/${entry.file}")
        }
        return bytes
    }

    @Throws(IOException::class)
    fun syncPack(
        region: String,
        targetDir: File,
        onProgress: ((doneBytes: Long, totalBytes: Long) -> Unit)? = null
    ): File {
        val catalog = fetchCatalog(region)
        val regionRoot = File(targetDir, region).apply { mkdirs() }
        val total = catalog.totalBytes
        var done = 0L

        for (entry in catalog.files) {
            requireSafeName(entry.dir)
            requireSafeName(entry.file)
            val dir = File(regionRoot, entry.dir).apply { mkdirs() }
            val dest = File(dir, entry.file)
            if (dest.isFile && dest.length() == entry.bytes && sha256Hex(dest.readBytes()) == entry.sha256) {
                done += entry.bytes
                onProgress?.invoke(done, total)
                continue
            }
            val data = fetchFile(region, entry)
            val tmp = File(dir, ".${entry.file}.tmp")
            tmp.writeBytes(data)
            if (!tmp.renameTo(dest)) {
                dest.writeBytes(data)
                tmp.delete()
            }
            done += entry.bytes
            onProgress?.invoke(done, total)
        }
        return regionRoot
    }

    private fun httpGetBytes(urlStr: String): ByteArray {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 30_000
            readTimeout = 60_000
        }
        try {
            val code = conn.responseCode
            if (code != HttpURLConnection.HTTP_OK) {
                throw IOException("HTTP $code for $urlStr")
            }
            conn.inputStream.use { input ->
                val out = ByteArrayOutputStream()
                val buf = ByteArray(16_384)
                while (true) {
                    val n = input.read(buf)
                    if (n < 0) break
                    out.write(buf, 0, n)
                }
                return out.toByteArray()
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun enc(value: String): String = URLEncoder.encode(value, "UTF-8")

    private fun requireSafeName(value: String) {
        if (value.isEmpty() || value == "." || value == ".." || value.contains('/') || value.contains('\\')) {
            throw IOException("Invalid path component: $value")
        }
    }

    private fun sha256Hex(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        val sb = StringBuilder(digest.size * 2)
        for (b in digest) sb.append(String.format("%02x", b))
        return sb.toString()
    }
}
