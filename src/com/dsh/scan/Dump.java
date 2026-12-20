package com.dsh.scan;

import android.content.Context;
import android.graphics.Bitmap;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * 抓帧落盘：把「网络真正吃进去的那 320×320」和「吐出来的逆深度」原样存下来。
 *
 * 为什么要存**输入**而不只是成品图：P0 的验收是「和 PC 上同一份 onnx 结果一致」，
 * 只有把输入原封不动交给 PC 重算，才能区分「模型算错」和「前处理不一致」。
 * 存成品图看不出这件事。
 *
 * 落点：/sdcard/Android/data/com.dsh.scan/files/dump/<时间戳>_*
 *   _in.png    320×320 RGB（网络输入，无损）
 *   _inv.png   逆深度可视化（灰度，近=亮，2%~98% 拉伸）
 *   _inv.f32   逆深度原始 float32 小端（行优先），给 PC 做数值对拍
 *   _meta.txt  尺寸 / provider / 耗时 / 旋转角
 */
final class Dump {

    static File dir(Context c) {
        File base = c.getExternalFilesDir(null);
        if (base == null) base = c.getFilesDir();
        File d = new File(base, "dump");
        d.mkdirs();
        return d;
    }

    /** 返回本次 dump 的目录（供 Toast 显示）。 */
    static File save(Context ctx, String tag, int n, float[] inv, int[] inRgb, int[] invArgb, String meta)
            throws IOException {
        File d = dir(ctx);
        File fIn = new File(d, tag + "_in.png");
        writePng(inRgb, n, fIn);
        writePng(invArgb, n, new File(d, tag + "_inv.png"));

        // 原始 float32：PC 侧用 numpy 直接 fromfile，不用猜格式
        ByteBuffer bb = ByteBuffer.allocate(4 * n * n).order(ByteOrder.LITTLE_ENDIAN);
        bb.asFloatBuffer().put(inv);
        try (OutputStream os = new FileOutputStream(new File(d, tag + "_inv.f32"))) {
            os.write(bb.array());
        }

        try (Writer w = new OutputStreamWriter(new FileOutputStream(new File(d, tag + "_meta.txt")), "UTF-8")) {
            w.write(meta);
        }
        return d;
    }

    private static void writePng(int[] argb, int n, File f) throws IOException {
        Bitmap b = Bitmap.createBitmap(n, n, Bitmap.Config.ARGB_8888);
        b.setPixels(argb, 0, n, 0, 0, n, n);
        try (OutputStream os = new FileOutputStream(f)) {
            b.compress(Bitmap.CompressFormat.PNG, 100, os);
        } finally {
            b.recycle();
        }
    }

    static String stamp() {
        java.text.SimpleDateFormat f = new java.text.SimpleDateFormat("MMdd-HHmmss", java.util.Locale.US);
        return f.format(new java.util.Date());
    }
}
