package com.dsh.scan;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import android.util.Log;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/**
 * ZipDepth 单目深度（相对逆深度，近=大）—— ONNX Runtime 版。
 *
 * 输入约定（照 onnx_README，别自己加 ImageNet 标准化：网络内部已经做了，做两遍就废）：
 *   pixel_values  float32 [1, 3, N, N]，RGB，值域 [0, 1]，N 必须是 32 的倍数
 *   predicted_depth float32 [1, 1, N, N]，**相对逆深度**，Z = 1/(s·inv)，s 由下游给
 *
 * 三个实测坑：
 *  1. 输入张量每帧新建会把 GC 拖垮（320² float = 400 KB/帧），必须复用 direct buffer。
 *  2. 输出**一定要拷出来**再用：Result 一 close，native 那块内存就没了
 *     （症状是画面像雪花、偶发 SIGSEGV）。
 *  3. `addXnnpack` 之后别再调 `setIntraOpNumThreads` 指望它生效 —— 线程数走 EP 的 map。
 */
final class DepthNet implements AutoCloseable {

    private static final String TAG = "DshScanNet";

    static final String CPU = "cpu";
    static final String XNN = "xnnpack";
    static final String NNAPI = "nnapi";

    final int n;
    final String provider;
    private final OrtEnvironment env;
    private final OrtSession ses;
    private final String inName, outName;
    private final ByteBuffer inBytes;
    private final FloatBuffer inF;
    private final float[] out;

    DepthNet(byte[] model, int n, String provider, int threads) throws OrtException {
        this.n = n;
        this.provider = provider;
        this.env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions o = new OrtSession.SessionOptions();
        o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        o.setInterOpNumThreads(1);
        o.setIntraOpNumThreads(threads);
        o.setMemoryPatternOptimization(true);
        if (XNN.equals(provider)) {
            Map<String, String> m = new HashMap<>();
            m.put("intra_op_num_threads", String.valueOf(threads));
            m.put("layout", "NCHW");
            o.addXnnpack(m);
        } else if (NNAPI.equals(provider)) {
            o.addNnapi();
        }
        this.ses = env.createSession(model, o);
        this.inName = ses.getInputNames().iterator().next();
        this.outName = ses.getOutputNames().iterator().next();
        this.inBytes = ByteBuffer.allocateDirect(4 * 3 * n * n).order(ByteOrder.nativeOrder());
        this.inF = inBytes.asFloatBuffer();
        this.out = new float[n * n];
    }

    String describe() {
        return provider + " " + n + "×" + n + " · 输入 " + inName + " → 输出 " + outName;
    }

    /** chw 长度必须是 3*n*n（RGB、[0,1]、NCHW）。返回内部复用的 n*n 逆深度。 */
    float[] run(float[] chw) throws OrtException {
        inF.clear();
        inF.put(chw);
        inF.clear();
        try (OnnxTensor t = OnnxTensor.createTensor(env, inF, new long[] { 1, 3, n, n })) {
            try (OrtSession.Result r = ses.run(Collections.singletonMap(inName, t))) {
                FloatBuffer fb = ((OnnxTensor) r.get(0)).getFloatBuffer();
                fb.get(out);
            }
        }
        return out;
    }

    /** 预热：第一帧总要吃一次图优化 + 内存分配，别把它算进性能数字里。 */
    void warmup() {
        // 预热失败不代表会话不可用（真正跑 run 时会再抛一次，那里有统一的报错通路），
        // 所以这里不中断，但要留日志 —— 否则"每次第一帧都慢 3 倍"会查不到原因。
        try { run(new float[3 * n * n]); } catch (Exception e) { Log.w(TAG, "warmup 失败", e); }
    }

    @Override public void close() {
        // 关会话失败没有补救手段（native 资源会被进程回收），留日志便于确认"有没有真的关"。
        try { ses.close(); } catch (Exception e) { Log.w(TAG, "close 失败", e); }
    }

    static byte[] readAll(InputStream in) throws IOException {
        ByteArrayOutputStream bo = new ByteArrayOutputStream(24 << 20);
        byte[] b = new byte[1 << 16];
        int k;
        while ((k = in.read(b)) > 0) bo.write(b, 0, k);
        return bo.toByteArray();
    }
}
