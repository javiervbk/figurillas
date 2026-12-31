package mx.ipn.escom.benchfig

/**
 * Latency of the exported models on the device, with ONNX Runtime (Section IV-C, Table V).
 *
 * Only session.run() is timed, as in the desktop reference (experiments/e6_prepare_tablet.py).
 * Every model runs with 1, 2, 4 and 8 CPU threads and with the NNAPI provider: 10 warm-up and
 * 50 timed passes, 3 s of rest between settings and 10 s between models.
 *
 * Reads from Android/data/mx.ipn.escom.benchfig/files/ :
 *   models/              the .onnx files
 *   inputs/input_N.bin   float32 tensor of 1x3xNxN, the same bytes used on the desktop
 * and writes tablet_runs_<time>.csv in the same folder, with the columns of
 * measurements/e6_tablet_runs.csv.
 */

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.app.Activity
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Locale

class MainActivity : Activity() {

    private val warmUp = 10
    private val runs = 50
    private val restBetweenSettingsMs = 3_000L
    private val restBetweenModelsMs = 10_000L

    private data class Setting(val name: String, val threads: Int, val nnapi: Boolean)

    private val settings = listOf(1, 2, 4, 8).map { Setting("cpu_${it}h", it, false) } +
            if (Build.VERSION.SDK_INT >= 27) listOf(Setting("nnapi", 4, true)) else emptyList()

    private val folder: File get() = getExternalFilesDir(null)!!
    private lateinit var log: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // With the screen off the system slows the threads down.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        listOf("models", "inputs").forEach { File(folder, it).mkdirs() }

        log = TextView(this).apply { textSize = 11f }
        val start = Button(this).apply { text = "Run every model and setting" }
        start.setOnClickListener {
            start.isEnabled = false
            Thread {
                try {
                    measureAll()
                } catch (e: Throwable) {
                    write("ERROR ${e.javaClass.simpleName}: ${e.message}")
                } finally {
                    runOnUiThread { start.isEnabled = true }
                }
            }.start()
        }
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 48, 32, 32)
            addView(start)
            addView(log)
        }
        setContentView(ScrollView(this).apply { addView(column) })
        write("${Build.MANUFACTURER} ${Build.MODEL}, API ${Build.VERSION.SDK_INT}, ${Runtime.getRuntime().availableProcessors()} cores")
        write("${models().size} models in ${File(folder, "models").absolutePath}")
    }

    private fun models() = File(folder, "models").listFiles { f -> f.name.endsWith(".onnx") }.orEmpty().sortedBy { it.name }

    private fun write(line: String) = runOnUiThread { log.append(line + "\n") }

    /** Battery temperature in degrees Celsius. */
    private fun temperature(): Double {
        val status = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        return (status?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1) / 10.0
    }

    /** Thermal status declared by the system; 0 is "none", -1 if it is not available. */
    private fun thermalStatus(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) getSystemService(PowerManager::class.java).currentThermalStatus else -1

    private fun percentile(sorted: DoubleArray, p: Double): Double {
        val position = p / 100.0 * (sorted.size - 1)
        val i = position.toInt()
        return if (i + 1 < sorted.size) sorted[i] + (position - i) * (sorted[i + 1] - sorted[i]) else sorted[i]
    }

    private fun input(side: Long): ByteBuffer {
        val bytes = File(folder, "inputs/input_$side.bin").readBytes()
        return ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.LITTLE_ENDIAN).apply { put(bytes); rewind() }
    }

    /** Loads the model, runs it and returns the columns load_ms ... output_max. */
    private fun measure(model: File, setting: Setting): String {
        val environment = OrtEnvironment.getEnvironment()
        val options = OrtSession.SessionOptions()
        options.setIntraOpNumThreads(setting.threads)
        options.setInterOpNumThreads(1)
        if (setting.nnapi) options.addNnapi()

        val before = System.nanoTime()
        val session = environment.createSession(model.absolutePath, options)
        val loadMs = (System.nanoTime() - before) / 1e6
        val name = session.inputNames.first()
        val shape = (session.inputInfo[name]!!.info as TensorInfo).shape
        val tensor = OnnxTensor.createTensor(environment, input(shape.last()).asFloatBuffer(), shape)

        repeat(warmUp) { session.run(mapOf(name to tensor)).close() }
        val times = DoubleArray(runs)
        var sum = 0.0
        var count = 0L
        var minimum = Double.MAX_VALUE
        var maximum = -Double.MAX_VALUE
        for (i in 0 until runs) {
            val start = System.nanoTime()
            val result = session.run(mapOf(name to tensor))
            times[i] = (System.nanoTime() - start) / 1e6
            if (i == runs - 1) {                       // signature of the output, to compare it with the desktop
                val values = (result[0] as OnnxTensor).floatBuffer
                while (values.hasRemaining()) {
                    val v = values.get().toDouble()
                    sum += v
                    count++
                    minimum = minOf(minimum, v)
                    maximum = maxOf(maximum, v)
                }
            }
            result.close()
        }
        tensor.close()
        session.close()
        times.sort()
        write("${model.nameWithoutExtension}, ${setting.name}: ${"%.1f".format(Locale.US, percentile(times, 50.0))} ms")
        return listOf(loadMs, percentile(times, 50.0), percentile(times, 25.0), percentile(times, 75.0), times.first(), times.last())
            .joinToString(",") { "%.3f".format(Locale.US, it) } + ",$runs,${shape.joinToString("x")}," +
                listOf(sum, sum / count, minimum, maximum).joinToString(",") { "%.9f".format(Locale.US, it) }
    }

    private fun measureAll() {
        val output = File(folder, "tablet_runs_${SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(System.currentTimeMillis())}.csv")
        output.writeText("device,soc_vendor,android_api,cores,model,setting,threads,provider,size_mb," +
                "load_ms,median_ms,p25_ms,p75_ms,min_ms,max_ms,n,input_shape,output_sum,output_mean,output_min,output_max," +
                "temp_start_c,temp_end_c,thermal_status,error\n")
        for (model in models()) {
            for (setting in settings) {
                val startC = temperature()
                val (columns, error) = try {
                    measure(model, setting) to ""
                } catch (e: Throwable) {               // NNAPI rejects the graphs with operators it cannot delegate
                    write("${model.nameWithoutExtension}, ${setting.name}: ${e.javaClass.simpleName}")
                    ",,,,,,0,,,,," to "${e.javaClass.simpleName}: ${e.message}".replace(",", ";").replace("\n", " ")
                }
                output.appendText(listOf("${Build.MANUFACTURER} ${Build.MODEL}", Build.HARDWARE, Build.VERSION.SDK_INT,
                    Runtime.getRuntime().availableProcessors(), model.nameWithoutExtension, setting.name, setting.threads,
                    if (setting.nnapi) "NNAPI" else "CPU", "%.2f".format(Locale.US, model.length() / 1e6), columns,
                    startC, temperature(), thermalStatus(), error).joinToString(",") + "\n")
                Thread.sleep(restBetweenSettingsMs)
            }
            Thread.sleep(restBetweenModelsMs)
        }
        write("Done: ${output.absolutePath}")
    }
}
