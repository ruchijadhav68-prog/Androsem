package org.androsem.reference

import android.os.Bundle
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Timer
import kotlin.concurrent.scheduleAtFixedRate

/** Harmless UI: all counters are simulated in memory; no private APIs or networking are used. */
class MainActivity : AppCompatActivity() {
    private var profile = "Benign"
    private var reads = 0; private var writes = 0; private var events = 0
    private val telemetry = mutableListOf<JSONObject>()
    private var timer: Timer? = null
    private lateinit var status: TextView
    override fun onCreate(state: Bundle?) { super.onCreate(state)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(32,32,32,32) }
        val choices = Spinner(this).apply { adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, arrayOf("Benign", "Ransomware-like", "Spyware-like", "SMS-malware-like", "Adware-like")); onItemSelectedListener = object: android.widget.AdapterView.OnItemSelectedListener { override fun onNothingSelected(p0: android.widget.AdapterView<*>?) {} ; override fun onItemSelected(p0: android.widget.AdapterView<*>?, p1: android.view.View?, pos: Int, id: Long) { profile = getItemAtPosition(pos).toString() } } }
        status = TextView(this); root.addView(choices); root.addView(status)
        listOf("Start" to { start() }, "Pause" to { pause() }, "Stop" to { pause() }, "Reset" to { reset() }, "Export CSV" to { export("csv") }, "Export JSON" to { export("json") }).forEach { (name, action) -> root.addView(Button(this).apply { text=name; setOnClickListener { action() } }) }
        root.addView(TextView(this).apply { text="Synthetic research simulator. Sensitive events are counters only; exports can be added through Storage Access Framework without permissions." })
        setContentView(root); render()
    }
    private fun start() { pause(); timer = Timer().also { it.scheduleAtFixedRate(0, 5000) { runOnUiThread { tick() } } } }
    private fun pause() { timer?.cancel(); timer = null }
    private fun reset() { pause(); reads=0; writes=0; events=0; telemetry.clear(); render() }
    private fun tick() { when(profile) { "Ransomware-like" -> { reads += 5; writes += 4; events += 3 }; "Spyware-like", "SMS-malware-like", "Adware-like" -> events += 3; else -> reads += 1 }; telemetry += JSONObject().put("timestamp", System.currentTimeMillis()).put("profile", profile).put("file_read_count", reads).put("file_write_count", writes).put("simulated_event_count", events).put("source_dataset", "AndroSem-Synthetic"); render() }
    private fun export(format: String) { val directory = File(filesDir, "exports").apply { mkdirs() }; val output = File(directory, "telemetry.$format"); output.writeText(if (format == "json") JSONArray(telemetry).toString(2) else "timestamp,profile,file_read_count,file_write_count,simulated_event_count\n" + telemetry.joinToString("\n") { "${it.getLong("timestamp")},${it.getString("profile")},${it.getInt("file_read_count")},${it.getInt("file_write_count")},${it.getInt("simulated_event_count")}" }); Toast.makeText(this, "Exported inside app-private storage: ${output.name}", Toast.LENGTH_LONG).show() }
    private fun render() { status.text = "Profile: $profile\nSimulated reads: $reads\nSimulated writes: $writes\nSimulated sensitive events: $events\nThreshold status: ${if (events + writes > 10) "illustrative threshold exceeded" else "normal"}" }
    override fun onDestroy() { pause(); super.onDestroy() }
}
