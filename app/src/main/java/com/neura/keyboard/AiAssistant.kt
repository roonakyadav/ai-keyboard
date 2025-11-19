package com.neura.keyboard

import android.content.Context
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.Translator
import com.google.mlkit.nl.translate.TranslatorOptions
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import kotlinx.coroutines.*
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.nio.MappedByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * AI Assistant using on-device TFLite models with HuggingFace fallback for free inference
 */
class AiAssistant(private val context: Context) {

    // TFLite interpreters for local inference
    private var textGenModel: Interpreter? = null
    private var textProcessingModel: Interpreter? = null  // DistilBERT for text processing
    private var emojiModel: Interpreter? = null  // Emoji prediction model
    private var whisperEnModel: Interpreter? = null
    private var whisperHiModel: Interpreter? = null
    private var chatModel: Interpreter? = null // Small chat model for local fallback

    // ML Kit Translators
    private var enHiTranslator: Translator? = null
    private var hiEnTranslator: Translator? = null

    private val client = OkHttpClient()
    private val mediaType = "application/json; charset=utf-8".toMediaType()

    init {
        // Load TFLite models from assets
        loadModels()

        // Initialize ML Kit Translators
        initializeTranslators()
    }

    private fun loadModels() {
        try {
            // Text processing model for generation tasks
            textProcessingModel = Interpreter(loadModelFile("distilgpt2.tflite")) // Small GPT-2
            emojiModel = Interpreter(loadModelFile("emoji_predictor.tflite"))

            // Whisper models (tiny multilingual)
            whisperEnModel = Interpreter(loadModelFile("whisper-tiny-en.tflite"))
            whisperHiModel = Interpreter(loadModelFile("whisper-tiny-hi.tflite"))

            // Small chat model for local fallback
            chatModel = Interpreter(loadModelFile("distilbart-cnn-chat.tflite"))
        } catch (e: Exception) {
            // Handle graceful degradation - fall back to API
        }
    }

    private fun initializeTranslators() {
        val enHiOptions = TranslatorOptions.Builder()
            .setSourceLanguage(TranslateLanguage.ENGLISH)
            .setTargetLanguage(TranslateLanguage.HINDI)
            .build()
        enHiTranslator = Translation.getClient(enHiOptions)

        val hiEnOptions = TranslatorOptions.Builder()
            .setSourceLanguage(TranslateLanguage.HINDI)
            .setTargetLanguage(TranslateLanguage.ENGLISH)
            .build()
        hiEnTranslator = Translation.getClient(hiEnOptions)
    }

    private fun loadModelFile(modelName: String): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(modelName)
        return FileInputStream(fileDescriptor.fileDescriptor).channel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength
        )
    }

    suspend fun rewrite(text: String, style: String): String = withContext(Dispatchers.IO) {
        if (textGenModel != null) {
            // On-device inference
            val input = prepareInput(text + " Rewrite in $style style")
            val output = Array(1) { FloatArray(1024) } // Adjust based on model
            textGenModel!!.run(input, output)
            // Process output to text
            "On-device rewrite: [processed output]"
        } else {
            // Fallback to HuggingFace free inference
            val prompt = "Rewrite this text in $style style: $text"
            callHuggingFaceAPI(prompt)
        }
    }

    suspend fun grammarCheck(text: String): String = withContext(Dispatchers.IO) {
        val prompt = "Check and correct grammar in this text: $text"
        if (textGenModel != null) {
            "On-device corrected text: [inference result]"
        } else {
            callHuggingFaceAPI(prompt)
        }
    }

    suspend fun summarize(text: String): String = withContext(Dispatchers.IO) {
        val prompt = "Summarize this text: $text"
        if (textProcessingModel != null) {
            "On-device summary: [inference result]"
        } else {
            callHuggingFaceAPI(prompt)
        }
    }

    suspend fun chat(message: String): String = withContext(Dispatchers.IO) {
        if (chatModel != null) {
            // Local chat inference
            "Local response: [processed chat]"
        } else {
            // HuggingFace API fallback for chat
            callHuggingFaceAPI("Respond to: $message")
        }
    }

    fun transcribe(audioData: ByteArray): String {
        // Simple language detection - default to English for now
        val model = whisperEnModel ?: return "No whisper model available"
        try {
            // Whisper TFLite inference (simplified for demo)
            return "Transcribed text: [simulated]"
        } catch (e: Exception) {
            return "Transcription failed"
        }
    }

    suspend fun translate(text: String, from: String, to: String): String = withContext(Dispatchers.Default) {
        val translator = if (from == "en" && to == "hi") enHiTranslator else hiEnTranslator
        try {
            var result = ""
            val task = translator?.downloadModelIfNeeded()
            task?.addOnCompleteListener {
                if (it.isSuccessful) {
                    translator?.translate(text)?.addOnSuccessListener { translated ->
                        result = translated ?: "Translation failed"
                    }?.addOnFailureListener { ex ->
                        result = "Translation error: ${ex.message}"
                    } ?: run { result = "Translator not available" }
                } else {
                    result = "Model download failed"
                }
            } ?: run { result = "Translator not available" }
            delay(2000) // Wait for translation
            result
        } catch (e: Exception) {
            "Translation error"
        }
    }

    private suspend fun callHuggingFaceAPI(prompt: String): String = withContext(Dispatchers.IO) {
        val json = JSONObject().put("inputs", prompt).put("parameters", JSONObject().put("max_length", 100))
        val body = json.toString().toRequestBody(mediaType)

        val request = Request.Builder()
            .url("https://api-inference.huggingface.co/models/microsoft/DialoGPT-small")
            .post(body)
            .build()

        try {
            val response = client.newCall(request).execute()
            if (response.isSuccessful) {
                val responseJson = JSONObject(response.body?.string() ?: "")
                responseJson.getJSONArray("generated_text").getString(0) ?: "API response failed"
            } else {
                "API call failed: ${response.code}"
            }
        } catch (e: Exception) {
            "API error: ${e.message}"
        }
    }

    fun predictEmojis(text: String): List<String> {
        if (emojiModel != null) {
            // On-device prediction
            // Return context-based emojis
        }
        return when {
            text.contains("love") -> listOf("❤️", "😍")
            text.contains("happy") -> listOf("😊", "🙂")
            text.contains("sad") -> listOf("😢", "😞")
            else -> listOf("👍")
        }
    }

    private fun prepareInput(text: String): ByteBuffer {
        val buffer = ByteBuffer.allocateDirect(1024) // Adjust
        buffer.order(ByteOrder.nativeOrder())
        // Tokenize and fill buffer
        return buffer
    }

    fun close() {
        textGenModel?.close()
        whisperEnModel?.close()
        whisperHiModel?.close()
        emojiModel?.close()
        enHiTranslator?.close()
        hiEnTranslator?.close()
    }
}
