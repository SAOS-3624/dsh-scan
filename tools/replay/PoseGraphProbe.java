package com.dsh.scan;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.Locale;

/**
 * **任务 E 的离线探针**：在 `.tmp/rec/v9` 上跑完整管线（{@link Stitch} 当库用），
 * 再跑一遍「关键帧 → 回环检测 → 位姿图优化」，把优化前后的四项数字并排打出来。
 *
 * <h3>四项数字（方案 §6 的判据）</h3>
 * <ol>
 *   <li><b>轨迹累计长度</b>：逐帧位姿的折线长度（真实约 1 m）；</li>
 *   <li><b>地图包围盒三轴</b>：把同一个像素闸/体素参数融出来的地图 {@code extract} 后量三轴尺寸
 *       —— 前后**同一套代码**，只换位姿，所以比较是干净的；</li>
 *   <li><b>朝向最大偏离</b>：逐帧相机前向与第 0 帧前向的夹角的最大值（现状 130~180°）；</li>
 *   <li><b>回环</b>：检出了哪两帧（帧号）、yaw 搜索赢了多少度、RMS 多少。</li>
 * </ol>
 *
 * <h3>用法</h3>
 * <pre>
 *   java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-e com.dsh.scan.PoseGraphProbe .tmp/rec/v9 \
 *        [--kfstride 9] [--cap 32] [--noloop] [--nogph] [--ncc 0.55] [--minw 2] [--table]
 * </pre>
 *
 * <p>🔴 它**不改** {@link Stitch}：位姿图的接线由主代理做（见交接文档"要主代理怎么接线"）。
 */
final class PoseGraphProbe {

    public static void main(String[] a) throws Exception {
        if (a.length < 1) {
            System.out.println("用法: PoseGraphProbe <录制目录> [--kfstride N] [--cap N] [--noloop] [--nogph] [--ncc X] [--table]");
            return;
        }
        final File dir = new File(a[0]);
        int kfStride = Keyframes.DEFAULT_STRIDE, cap = Keyframes.DEFAULT_CAP, minW = 2;
        boolean noLoop = false, noGph = false, table = false, verbose = false;
        double ncc = 0.55;
        for (int i = 1; i < a.length; i++) {
            if ("--kfstride".equals(a[i]) && i + 1 < a.length) kfStride = Integer.parseInt(a[++i]);
            else if ("--cap".equals(a[i]) && i + 1 < a.length) cap = Integer.parseInt(a[++i]);
            else if ("--minw".equals(a[i]) && i + 1 < a.length) minW = Integer.parseInt(a[++i]);
            else if ("--maxz".equals(a[i]) && i + 1 < a.length) MAXZ = Float.parseFloat(a[++i]);
            else if ("--ncc".equals(a[i]) && i + 1 < a.length) ncc = Double.parseDouble(a[++i]);
            else if ("--noloop".equals(a[i])) noLoop = true;
            else if ("--nogph".equals(a[i])) noGph = true;
            else if ("--table".equals(a[i])) table = true;
            else if ("--v".equals(a[i])) { verbose = true; PoseGraph.grayDbg = true; }
        }

        // ═══════════ ① 读录制（和 Refilter 同一套规则）═══════════
        int n = 0;
        float cx = 0f, cy = 0f, invScale = 20000f;
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "meta.txt")))) {
            String ln;
            while ((ln = r.readLine()) != null) {
                final int eq = ln.indexOf('=');
                if (eq < 0) continue;
                final String k = ln.substring(0, eq).trim(), v = ln.substring(eq + 1).trim();
                if ("w".equals(k)) n = (int) Float.parseFloat(v);
                else if ("cx".equals(k)) cx = Float.parseFloat(v);
                else if ("cy".equals(k)) cy = Float.parseFloat(v);
                else if ("invScale".equals(k)) invScale = Float.parseFloat(v);
            }
        }
        if (n <= 0) { System.out.println("meta 里没有 w"); return; }
        if (!(cx > 0f)) cx = (n - 1) * 0.5f;
        if (!(cy > 0f)) cy = (n - 1) * 0.5f;

        final ArrayList<Float> fs = new ArrayList<>();
        final ArrayList<String[]> rows = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length < 6) continue;
                fs.add(Float.parseFloat(c[2].trim()));
                rows.add(c);
            }
        }
        final int frames = rows.size();
        if (frames == 0) { System.out.println("没有帧"); return; }

        final File rawF = new File(dir, "rawinv.f32");
        final boolean hasRaw = rawF.isFile() && rawF.length() > 0;
        final byte[] raw = hasRaw ? Rec.readAll(rawF) : Rec.invBytes(dir);
        final int nf = Math.min(frames, Rec.framesIn(raw, n, hasRaw));
        final byte[] grayBytes = Rec.readAll(new File(dir, "gray.u8"));

        // imu（--gyrofromimu 那一套：和 Refilter 完全一致，免得两条轨迹不是一条）
        final ArrayList<Double> gt = new ArrayList<>();
        final ArrayList<float[]> gv = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "imu.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length < 4 || "NaN".equals(c[1]) || c[1].isEmpty()) continue;
                gt.add(Long.parseLong(c[0]) * 1e-9);
                gv.add(new float[]{Float.parseFloat(c[1]), Float.parseFloat(c[2]), Float.parseFloat(c[3])});
            }
        }
        final ArrayList<Double> tcam = new ArrayList<>();
        final java.util.HashMap<String, Integer> col = new java.util.HashMap<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            final String[] h = r.readLine().split(",", -1);
            for (int i = 0; i < h.length; i++) col.put(h[i].trim(), i);
        }
        final int iCam = col.getOrDefault("tCamMs", -1);
        for (String[] c : rows) {
            tcam.add(iCam >= 0 && c.length > iCam ? Double.parseDouble(c[iCam].trim()) * 1e-3
                    : Long.parseLong(c[1].trim()) * 1e-9);
        }

        // ═══════════ ② 管线参数：和方案 §6 那组一致 ═══════════
        final float targetZ = 0.66f;
        DepthFilter.WIDE_INV = 3f;
        DepthFilter.HARD_CLAMP = false;
        Stitch.dropImpossible = false;
        Stitch.clampCorrection = true;
        Stitch.clampRotation = true;
        PoseGuard.setMaxFrameT(0.05f);
        PoseGuard.setMaxFrameR(1f);
        Tracker.colorGate = true;

        final DepthFilter filt = new DepthFilter(n);
        filt.smooth = false;
        final int iLo = col.getOrDefault("fLo", -1), iHi = col.getOrDefault("fHi", -1);
        if (iLo >= 0 && iHi >= 0 && rows.get(0).length > Math.max(iLo, iHi)) {
            filt.freezeTo(Float.parseFloat(rows.get(0)[iLo].trim()) / 3f,
                    Float.parseFloat(rows.get(0)[iHi].trim()) / 3f);
        }

        final float[] rawInv = new float[n * n];
        final int[] rgb = new int[n * n];
        Rec.readInv(raw, hasRaw, n, 0, invScale, rawInv);
        fillRgb(grayBytes, 0, n, rgb);
        if (!(filt.lo > 0f)) { filt.apply(rawInv, rgb); filt.freeze(); }
        else filt.apply(rawInv, rgb);
        final float s0 = 1f / (targetZ * filt.p50);

        System.out.printf(Locale.US, "%n══ PoseGraphProbe · %s ══%n", dir.getName());
        System.out.printf(Locale.US, "  %d 帧 / %d² / f=%.1f / 首帧 s0=%.4f（中位深度 %.2f m）%n",
                nf, n, fs.get(0), s0, targetZ);
        System.out.printf(Locale.US, "  关键帧：每 %d 帧一个、容量 %d（≈%.0f KB）%n",
                kfStride, cap, cap * (Keyframes.RES * Keyframes.RES * 5L + 64L) / 1024.0);
        PoseGraph.setIntrinsics(fs.get(0), cx, cy, n);

        // ═══════════ ③ 跑管线，同时抓关键帧 ═══════════
        final Stitch st = new Stitch(n);
        st.s = s0;
        final Keyframes kf = new Keyframes(cap);
        kf.stride = kfStride;

        final ArrayList<float[]> pose = new ArrayList<>();   // 每帧位姿（管线自己的）
        final ArrayList<float[]> kfDepth = new ArrayList<>(); // 只存"融进地图"的帧的深度（重建地图用）
        final ArrayList<Integer> kfDepthIdx = new ArrayList<>();
        final ArrayList<float[]> kfGrayFull = new ArrayList<>(); // 建关键帧时的全分辨率灰度（转完就扔）

        final float[][] Rabs = {{1, 0, 0, 0, 1, 0, 0, 0, 1}};
        final ArrayList<float[]> RabsAll = new ArrayList<>();
        final ArrayList<float[]> dtCam = new ArrayList<>();
        final float[] inv = new float[n * n];
        final float[] grayF = new float[n * n];
        final float[] depth = new float[n * n];
        final float[] gk = new float[n * n];
        double msPush = 0;
        int fused = 0;
        kfGrayFull.clear();
        for (int k = 0; k < nf; k++) {
            Rec.readInv(raw, hasRaw, n, k, invScale, rawInv);
            fillRgb(grayBytes, k, n, rgb);
            for (int i = 0; i < n * n; i++) grayF[i] = (k * n * n + i < grayBytes.length)
                    ? (grayBytes[k * n * n + i] & 0xff) : 0f;
            filt.apply(rawInv, rgb);
            filt.toRawInv(inv);

            float[] hint;
            if (k == 0) {
                hint = Icp.identity();
            } else {
                hint = st.prior.clone();
                final double ta = tcam.get(k - 1), tb = tcam.get(k);
                final float[] w = new float[3];
                for (int j = 0; j + 1 < gt.size(); j++) {
                    final double t0 = gt.get(j), t1 = gt.get(j + 1);
                    if (t1 <= ta || t0 >= tb) continue;
                    final double d = Math.min(t1, tb) - Math.max(t0, ta);
                    if (d <= 0) continue;
                    final float[] v = gv.get(j);
                    w[0] += v[0] * d; w[1] += v[1] * d; w[2] += v[2] * d;
                }
                // 设备系 → 相机系（App 的 DEVICE_TO_CAM）：(−gx, −gy, +gz)
                final float px = -w[0], py = -w[1], pz = w[2];
                final float th = (float) Math.sqrt(px * px + py * py + pz * pz);
                if (th > 1e-6f) {
                    final float ax = px / th, ay = py / th, az = pz / th;
                    final float sa = (float) Math.sin(th) / th;
                    final float bq = (1f - (float) Math.cos(th)) / (th * th);
                    final float[] e = {
                            1f - bq * (ay * ay + az * az), -az * sa + bq * ax * ay, ay * sa + bq * ax * az,
                            az * sa + bq * ax * ay, 1f - bq * (ax * ax + az * az), -ax * sa + bq * ay * az,
                            -ay * sa + bq * ax * az, ax * sa + bq * ay * az, 1f - bq * (ax * ax + ay * ay)};
                    final float[] rn = new float[9];
                    for (int r = 0; r < 3; r++) {
                        for (int c = 0; c < 3; c++) {
                            rn[r * 3 + c] = st.prior[r * 4] * e[c] + st.prior[r * 4 + 1] * e[3 + c]
                                    + st.prior[r * 4 + 2] * e[6 + c];
                        }
                    }
                    hint[0] = rn[0]; hint[1] = rn[1]; hint[2] = rn[2];
                    hint[4] = rn[3]; hint[5] = rn[4]; hint[6] = rn[5];
                    hint[8] = rn[6]; hint[9] = rn[7]; hint[10] = rn[8];
                }
            }

            // 陀螺**累积**绝对旋转：R_abs(k) = R_abs(k-1) · exp(ω_k)。
            // 它和管线无关（只用 imu.csv），是"姿态的真值"侧：v9 上积到末帧只有 3.0°。
            if (k > 0) {
                final double ta = tcam.get(k - 1), tb = tcam.get(k);
                final float[] w = new float[3];
                for (int j = 0; j + 1 < gt.size(); j++) {
                    final double ga = gt.get(j), gb = gt.get(j + 1);
                    if (gb <= ta || ga >= tb) continue;
                    final double d = Math.min(gb, tb) - Math.max(ga, ta);
                    if (d <= 0) continue;
                    final float[] v = gv.get(j);
                    w[0] += v[0] * d; w[1] += v[1] * d; w[2] += v[2] * d;
                }
                final float[] e = exp3(-w[0], -w[1], w[2]);
                final float[] R = new float[9];
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        R[r * 3 + c] = Rabs[0][r * 3] * e[c] + Rabs[0][r * 3 + 1] * e[3 + c]
                                + Rabs[0][r * 3 + 2] * e[6 + c];
                    }
                }
                Rabs[0] = R;
            }
            RabsAll.add(Rabs[0].clone());

            final float[] prevPose = k > 0 ? pose.get(k - 1) : null;
            final long t0 = System.nanoTime();
            st.push(inv, n, n, fs.get(k), cx, cy, rgb, hint);
            msPush += (System.nanoTime() - t0) / 1e6;
            pose.add(st.prior.clone());
            // 相机系帧间平移增量 td = R_{k−1}ᵀ·(t_k − t_{k−1})。
            // 世界系的 t 是"R 错着累出来的"，换掉 R 之后必须用它重新积分一次。
            if (k > 0) {
                final float dx = st.prior[3] - prevPose[3], dy = st.prior[7] - prevPose[7],
                        dz = st.prior[11] - prevPose[11];
                dtCam.add(new float[]{
                        prevPose[0] * dx + prevPose[1] * dy + prevPose[2] * dz,
                        prevPose[4] * dx + prevPose[5] * dy + prevPose[6] * dz,
                        prevPose[8] * dx + prevPose[9] * dy + prevPose[10] * dz});
            } else {
                dtCam.add(new float[]{0, 0, 0});
            }

            // 深度：和 FuseOnly 同一口径（1/(s·inv)），前后两张地图都用它
            MonoScale.toDepth(inv, st.s, depth);
            if (st.lastFused) {
                fused++;
                kfDepth.add(depth.clone());
                kfDepthIdx.add(k);
            }
            if (kf.due(k)) {
                System.arraycopy(grayF, 0, gk, 0, n * n);
                kf.add(k, st.prior, gk, depth, n, n);
            }
            if (table) {
                System.out.printf(Locale.US, "  %-3d %-10s fused=%d w=%d inl=%.2f corr=%5.0fmm%n",
                        k, st.lastTag, st.lastFused ? 1 : 0, st.lastFrameW, st.tracker.inlier,
                        st.tracker.lastCorrMm);
            }
        }
        System.out.printf(Locale.US, "  管线跑完：融合 %d/%d 帧，%.1f ms/帧，关键帧 %d 个（%.0f KB）%n",
                fused, nf, msPush / Math.max(1, nf), kf.size(), kf.bytes() / 1024.0);

        // ═══════════ ④ 优化前 ═══════════
        System.out.printf(Locale.US, "%n── ① 优化前（管线自己的位姿）──%n");
        final Stat before = measure(pose, "前");
        final ArrayList<float[]> rawPose = new ArrayList<>(pose);
        if (table) printPoses(pose, kf);

        // ═══════════ ④b 姿态用陀螺累积值（位置不动）═══════════
        //
        // 🔴 这是本任务量出来的关键事实：v9 的陀螺积分从第 0 帧到末帧只转了 **3.0°**，
        //    而管线自己的朝向偏离是 **175°**。管线的旋转是被 ICP 每帧"修正"掉的（平面场景里
        //    绕竖直轴的旋转几乎不可观测，ICP 的转角解一路滑）。所以位姿图里**姿态交给 IMU**、
        //    平移交给几何与回环 —— 这正是方案标题"IMU 与图像耦合"的意思。
        for (int k = 0; k < pose.size(); k++) {
            final float[] P = pose.get(k);
            final float[] R = RabsAll.get(k);
            System.arraycopy(R, 0, P, 0, 3);
            System.arraycopy(R, 3, P, 4, 3);
            System.arraycopy(R, 6, P, 8, 3);
            P[12] = 0; P[13] = 0; P[14] = 0; P[15] = 1;
        }
        // 平移重积分：位置是"上一帧位置 + R'_{k−1}·td_k"，R' 用陀螺姿态。
        // 原来 t 是用**错掉的** R 累出来的（每帧把相机系位移甩到错方向），
        // 这也是包围盒 2 m 的另一半原因（x 轴 1.85 m，而单帧只有 0.85 m）。
        for (int k = 1; k < pose.size(); k++) {
            final float[] P = pose.get(k), Q = pose.get(k - 1);
            final float[] td = dtCam.get(k);
            P[3] = Q[3] + Q[0] * td[0] + Q[1] * td[1] + Q[2] * td[2];
            P[7] = Q[7] + Q[4] * td[0] + Q[5] * td[1] + Q[6] * td[2];
            P[11] = Q[11] + Q[8] * td[0] + Q[9] * td[1] + Q[10] * td[2];
        }
        System.out.printf(Locale.US, "%n── ② 姿态改用陀螺累积 + 平移重积分──%n");
        final Stat gyroSt = measure(pose, "陀螺后");
        // 重力交叉校验：陀螺累积的 up 与加速度计的 up 差多少
        final double[] gAcc = accelMean(new File(dir, "imu.csv"));
        final float gx0 = (float) gAcc[0], gy0 = (float) gAcc[1], gz0 = (float) -gAcc[2];
        double gMax = 0;
        for (int k = 0; k < pose.size(); k++) {
            final float[] P = pose.get(k);
            final float[] R0 = rawPose.get(k);
            // 第 0 帧的 up 作为世界 up
            final float wx = R0[0] * gx0 + R0[1] * gy0 + R0[2] * gz0;
            final float wy = R0[4] * gx0 + R0[5] * gy0 + R0[6] * gz0;
            final float wz = R0[8] * gx0 + R0[9] * gy0 + R0[10] * gz0;
            final float ex = P[0] * gx0 + P[1] * gy0 + P[2] * gz0;
            final float ey = P[4] * gx0 + P[5] * gy0 + P[6] * gz0;
            final float ez = P[8] * gx0 + P[9] * gy0 + P[10] * gz0;
            final float c = (wx * ex + wy * ey + wz * ez)
                    / (float) Math.sqrt((wx * wx + wy * wy + wz * wz) * (ex * ex + ey * ey + ez * ez));
            gMax = Math.max(gMax, Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, c)))));
        }
        System.out.printf(Locale.US, "  重力交叉校验：陀螺累积的 up 与加速度计最大差 %.1f°%n", gMax);
        // 关键帧位姿同步成"陀螺姿态 + 原平移"
        for (int i = 0; i < kf.size(); i++) kf.setPose(i, pose.get(Math.min(pose.size() - 1, kf.frameAt(i))));

        // ═══════════ ⑤ 位姿图 ═══════════
        int loopN = 0;
        ArrayList<float[]> after = pose;
        double msLoop = 0, msOpt = 0;
        if (!noGph && kf.size() >= 3) {
            final PoseGraph pg = new PoseGraph(cap);
            for (int i = 0; i < kf.size(); i++) pg.addNode(kf.poseAt(i));
            // 链边：相邻关键帧（旋转信 0.02 rad，平移只信 0.15 m —— 平面场景沿面滑走）
            for (int i = 0; i < kf.size(); i++) {
                final float[] P = kf.poseAt(i);
                pg.addRotationPrior(i, new float[]{P[0], P[1], P[2], P[4], P[5], P[6], P[8], P[9], P[10]},
                        SIG_ROT_PRIOR);
            }
            for (int i = 1; i < kf.size(); i++) {
                pg.addEdge(i - 1, i, PoseGraph.relative(kf.poseAt(i - 1), kf.poseAt(i)),
                        0.10f, SIG_CHAIN_T, PoseGraph.CHAIN);
            }
            final PoseGraph.LoopParams lp = new PoseGraph.LoopParams();
            lp.nccMin = ncc;
            lp.sigTran = SIG_LOOP_T;
            lp.sigRot = SIG_LOOP_R;
            System.out.printf(Locale.US, "%n── ③ 回环检测 ──%n");
            final long tl = System.nanoTime();
            if (!noLoop) {
                // 第一轮：用管线位姿当搜索初值（位姿还歪着，正是最需要回环的时候）
                PoseGraph.detectLoops(kf, pg, lp, 1, true);
                loopN = PoseGraph.lastHits.size();
                for (PoseGraph.LoopHit h : PoseGraph.lastHits) {
                    System.out.printf(Locale.US, "     ✓ 回环 帧%3d ↔ 帧%3d｜yaw %+5.0f°｜灰度代价 %.2f｜深度重叠 %.2f｜相对平移 (%.0f,%.0f,%.0f) mm%n",
                            h.frameI, h.frameJ, h.yawDeg, h.rmsMm, h.inlier,
                            h.z[3] * 1000, h.z[7] * 1000, h.z[11] * 1000);
                }
                msLoop = (System.nanoTime() - tl) / 1e6;
            } else {
                System.out.println("  （--noloop：跳过）");
            }
            System.out.printf(Locale.US, "%n── ④ 位姿图优化 ──%n");
            final long to = System.nanoTime();
            pg.optimize(30, verbose);
            msOpt = (System.nanoTime() - to) / 1e6;
            // 第二轮回环：用优化后的位姿当搜索初值（初值好得多，能收更多对）
            if (!noLoop) {
                final int n2 = PoseGraph.detectLoops(kf, pg, lp, 1, true);
                if (n2 > 0) {
                    loopN += n2;
                    for (PoseGraph.LoopHit h : PoseGraph.lastHits) {
                        System.out.printf(Locale.US, "     ✓ 回环 帧%3d ↔ 帧%3d｜yaw %+5.0f°｜灰度代价 %.2f｜深度重叠 %.2f｜相对平移 (%.0f,%.0f,%.0f) mm%n",
                                h.frameI, h.frameJ, h.yawDeg, h.rmsMm, h.inlier,
                                h.z[3] * 1000, h.z[7] * 1000, h.z[11] * 1000);
                    }
                    final long t2 = System.nanoTime();
                    pg.optimize(30, verbose);
                    msOpt += (System.nanoTime() - t2) / 1e6;
                }
            }
            snapshotKeyframes(kf);          // 记下优化前的关键帧位姿（propagate 要用）
            for (int i = 0; i < kf.size(); i++) kf.setPose(i, pg.poseAt(i));
            after = propagate(pose, kf);
            System.out.printf(Locale.US, "  回环 %.0f ms / 优化 %.0f ms%n", msLoop, msOpt);
        } else {
            System.out.println("  （--nogph 或关键帧不足：不优化）");
        }

        // ═══════════ ⑥ 优化后 ═══════════
        System.out.printf(Locale.US, "%n── ⑤ 优化后（关键帧位姿图 + 插值到每一帧）──%n");
        final Stat aft = measure(after, "后");
        if (table) printPoses(after, kf);

        // ═══════════ ⑦ 重建地图（前后同一套代码，只换位姿）═══════════
        System.out.printf(Locale.US, "%n── ⑥ 地图包围盒（%d 个融合帧，同一套 TSDF/extract）──%n", kfDepth.size());
        final Cloud mb = rebuild(kfDepthIdx, kfDepth, rawPose, n, fs.get(0), cx, cy, minW);
        final Cloud mg = rebuild(kfDepthIdx, kfDepth, pose, n, fs.get(0), cx, cy, minW);
        final Cloud ma = rebuild(kfDepthIdx, kfDepth, after, n, fs.get(0), cx, cy, minW);
        final float[] bb = bbox(mb), bg = bbox(mg), ba = bbox(ma);
        System.out.printf(Locale.US, "  优化前：%s（%d 点）%n", fmt(bb), mb.n);
        System.out.printf(Locale.US, "  陀螺姿态：%s（%d 点）%n", fmt(bg), mg.n);
        System.out.printf(Locale.US, "  优化后：%s（%d 点）%n", fmt(ba), ma.n);
        System.out.printf(Locale.US, "  三轴变化：%.2f → %.2f / %.2f → %.2f / %.2f → %.2f 米%n",
                bb[0], ba[0], bb[1], ba[1], bb[2], ba[2]);
        P_LO = 0.05f; P_HI = 0.95f;
        System.out.printf(Locale.US, "  5~95%% 分位：优化前 %s / 优化后 %s%n",
                fmt(bbox(mb)), fmt(bbox(ma)));
        P_LO = 0.02f; P_HI = 0.98f;
        // 参考：只融第 1 个融合帧（无任何位姿漂移）—— 这是"位姿全对"时能到的最小包围盒
        {
            final ArrayList<Integer> one = new ArrayList<>();
            final ArrayList<float[]> oneD = new ArrayList<>();
            one.add(kfDepthIdx.get(0));
            oneD.add(kfDepth.get(0));
            final Cloud c1 = rebuild(one, oneD, after, n, fs.get(0), cx, cy, 1);
            System.out.printf(Locale.US, "  参考：单个融合帧（帧 %d，无漂移）%s（%d 点）%n",
                    kfDepthIdx.get(0), fmt(bbox(c1)), c1.n);
        }

        // ═══════════ ⑧ 汇总 ═══════════
        System.out.printf(Locale.US, "%n── 结论（判据：包围盒 <1.2 m、朝向 <20°）──%n");
        System.out.printf(Locale.US, "  轨迹累计   %.2f m → %.2f m（真实约 1 m）%n", before.path, aft.path);
        System.out.printf(Locale.US, "  包围盒最大 %.2f m →（陀螺姿态 %.2f m）→ %.2f m%n",
                maxOf(bb), maxOf(bg), maxOf(ba));
        System.out.printf(Locale.US, "  朝向最大偏离 %.1f° →（陀螺姿态 %.1f°）→ %.1f°%n",
                before.headingDeg, gyroSt.headingDeg, aft.headingDeg);
        System.out.printf(Locale.US, "  回扫闭合 |t末−t首| %.2f m → %.2f m%n", before.closure, aft.closure);
        System.out.printf(Locale.US, "  回环 %d 条%n", loopN);
        System.out.printf(Locale.US, "  内存：关键帧 %.0f KB（%d 条 × %d B）；融合帧深度 %d × %.0f KB = %.1f MB%n",
                kf.bytes() / 1024.0, kf.size(), (Keyframes.RES * Keyframes.RES * 5 + 64),
                kfDepth.size(), n * n * 4 / 1024.0, kfDepth.size() * n * n * 4 / 1048576.0);
        System.out.printf(Locale.US, "  耗时：管线 %.1f ms/帧；回环检测 %.0f ms；位姿图优化 %.0f ms%n",
                msPush / Math.max(1, nf), msLoop, msOpt);
    }

    // ───────────────────── 指标 ─────────────────────

    static final class Stat {
        double path, closure, headingDeg;
    }

    private static Stat measure(ArrayList<float[]> p, String tag) {
        final Stat s = new Stat();
        for (int i = 1; i < p.size(); i++) {
            final float[] x = p.get(i), y = p.get(i - 1);
            s.path += Math.sqrt(sq(x[3] - y[3]) + sq(x[7] - y[7]) + sq(x[11] - y[11]));
        }
        final float[] f0 = fwd(p.get(0));
        double mx = 0;
        for (float[] T : p) {
            final float[] f = fwd(T);
            final double c = f0[0] * f[0] + f0[1] * f[1] + f0[2] * f[2];
            mx = Math.max(mx, Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, c)))));
        }
        s.headingDeg = mx;
        final float[] a = p.get(0), b = p.get(p.size() - 1);
        s.closure = Math.sqrt(sq(b[3] - a[3]) + sq(b[7] - a[7]) + sq(b[11] - a[11]));
        float lx = 1e9f, hx = -1e9f, ly = 1e9f, hy = -1e9f, lz = 1e9f, hz = -1e9f;
        for (float[] T : p) {
            lx = Math.min(lx, T[3]); hx = Math.max(hx, T[3]);
            ly = Math.min(ly, T[7]); hy = Math.max(hy, T[7]);
            lz = Math.min(lz, T[11]); hz = Math.max(hz, T[11]);
        }
        System.out.printf(Locale.US, "  轨迹 %.2f m｜朝向最大偏离 %.1f°｜闭合 %.2f m｜位置范围 %.2f / %.2f / %.2f m%n",
                s.path, s.headingDeg, s.closure, hx - lx, hy - ly, hz - lz);
        return s;
    }

    private static float[] fwd(float[] T) {
        final float L = (float) Math.sqrt(T[2] * T[2] + T[6] * T[6] + T[10] * T[10]);
        return new float[]{T[2] / L, T[6] / L, T[10] / L};
    }

    private static double sq(double x) { return x * x; }

    /** 把关键帧的（优化后）位姿传播到每一帧：保留每帧相对**相邻关键帧**的局部偏移。 */
    static ArrayList<float[]> propagate(ArrayList<float[]> old, Keyframes kf) {
        final int nk = kf.size();
        final ArrayList<float[]> out = new ArrayList<>(old.size());
        int a = 0;
        for (int k = 0; k < old.size(); k++) {
            while (a + 1 < nk && kf.frameAt(a + 1) <= k) a++;
            final float[] TaOld = kf.poseAt(a);       // 注意：kf 的 pose 已经被优化过
            // 用"当前帧相对该关键帧的局部偏移"保持不变
            final float[] local = PoseGraph.relative(kfPoseOld(kf, a), old.get(k));
            final float[] candA = PoseGraph.compose(TaOld, local);

            if (a + 1 < nk) {
                final int fa = kf.frameAt(a), fb = kf.frameAt(a + 1);
                final float w = (k - fa) / (float) Math.max(1, fb - fa);
                final float[] localB = PoseGraph.relative(kfPoseOld(kf, a + 1), old.get(k));
                final float[] candB = PoseGraph.compose(kf.poseAt(a + 1), localB);
                out.add(PoseGraph.interpolate(candA, candB, w));
            } else {
                out.add(candA);
            }
        }
        return out;
    }

    /**
     * 关键帧**优化前**的位姿。
     *
     * <p>🔴 {@link Keyframes#poseAt} 在优化后会被 {@code setPose} 覆写，而传播时要的是"旧位姿"。
     * 所以优化前 Probe 把旧位姿另存一份（见 {@link #KF_OLD}）。
     */
    static final ArrayList<float[]> KF_OLD = new ArrayList<>();

    private static float[] kfPoseOld(Keyframes kf, int i) {
        return i < KF_OLD.size() ? KF_OLD.get(i) : kf.poseAt(i);
    }

    static void snapshotKeyframes(Keyframes kf) {
        KF_OLD.clear();
        for (int i = 0; i < kf.size(); i++) KF_OLD.add(kf.poseAt(i).clone());
    }

    /** 重建时把深度截到多少米（8 = 不截）。判据"包围盒 < 1.2 m"只有在**近处几何**上才有意义。 */
    static float MAXZ = 8f;

    private static Cloud rebuild(ArrayList<Integer> idx, ArrayList<float[]> depths,
                                 ArrayList<float[]> poses, int n, float f, float cx, float cy, int minW) {
        final Tsdf t = new Tsdf(0.05f, 0.10f, 4000);
        final float[] clipped = MAXZ < 8f ? new float[n * n] : null;
        for (int i = 0; i < idx.size(); i++) {
            final int k = idx.get(i);
            float[] d = depths.get(i);
            if (clipped != null) {
                for (int p = 0; p < n * n; p++) clipped[p] = d[p] <= MAXZ ? d[p] : 0f;
                d = clipped;
            }
            t.integrate(d, n, n, f, cx, cy, poses.get(k), 2, null, null);
        }
        Cloud c = t.extract(400000, minW);
        if (c.n < 2000) c = t.extract(400000, 1);
        return c;
    }

    /**
     * **面厚**：朝 ±z 的点按 z 分 40 箱，取最大簇，报它相对均值的 RMS。
     *
     * <p>为什么需要它：包围盒会被"远处的房间几何"和"真实摇镜范围"顶住（见交接文档），
     * 而面厚只反映**位姿错没错** —— 同一面背板被 27 帧写进不同位置就会变厚。
     * 和 {@code FuseOnly.report()} 同一套口径（本方法简化了，只做 z 向面）。
     */
    static void planeThick(String tag, Cloud c) {
        int m = 0;
        final float[] zs = new float[c.n];
        for (int i = 0; i < c.n; i++) {
            final float nx = c.nx[i], ny = c.ny[i], nz = c.nz[i];
            final float L = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (!(L > 0.5f)) continue;
            if (Math.abs(nz / L) < 0.92f) continue;
            zs[m++] = c.z[i];
        }
        if (m < 100) { System.out.printf(Locale.US, "    %-6s 朝±z 的点太少（%d）%n", tag, m); return; }
        final float[] v = java.util.Arrays.copyOf(zs, m);
        java.util.Arrays.sort(v);
        final float lo = v[0], hi = v[m - 1];
        final int NB = 40;
        final float w = (hi - lo) / NB;
        if (!(w > 1e-5f)) return;
        final int[] h = new int[NB + 1];
        for (int i = 0; i < m; i++) h[Math.min(NB, (int) ((v[i] - lo) / w))]++;
        int best = 0;
        for (int b = 1; b <= NB; b++) if (h[b] > h[best]) best = b;
        final float ctr = lo + (best + 0.5f) * w;
        final float tol = Math.max(0.06f, w * 2f);
        double sum = 0, sum2 = 0;
        int cnt = 0;
        for (int i = 0; i < m; i++) {
            if (Math.abs(v[i] - ctr) > tol) continue;
            sum += v[i]; sum2 += (double) v[i] * v[i]; cnt++;
        }
        if (cnt < 50) { System.out.printf(Locale.US, "    %-6s 主簇点太少（%d）%n", tag, cnt); return; }
        final double mean = sum / cnt;
        final double rms = Math.sqrt(Math.max(0, sum2 / cnt - mean * mean));
        System.out.printf(Locale.US, "    %-6s 主平面 z=%.2f m，%d 点，厚度 RMS %.1f mm%n",
                tag, mean, cnt, rms * 1000);
    }

    private static float P_LO = 0.02f, P_HI = 0.98f;
    /** 三轴尺寸（分位裁剪，剔掉零星鬼点；同时把原始 min/max 也留在后面）。 */
    private static float[] bbox(Cloud c) {
        if (c.n == 0) return new float[4];
        final float[] xs = new float[c.n], ys = new float[c.n], zs = new float[c.n];
        for (int i = 0; i < c.n; i++) { xs[i] = c.x[i]; ys[i] = c.y[i]; zs[i] = c.z[i]; }
        java.util.Arrays.sort(xs); java.util.Arrays.sort(ys); java.util.Arrays.sort(zs);
        final int lo = (int) (c.n * P_LO), hi = Math.max(lo, (int) (c.n * P_HI) - 1);
        System.out.printf(Locale.US, "    （分位 %.0f~%.0f%%：raw min/max x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f]）%n",
                P_LO * 100, P_HI * 100, xs[0], xs[c.n - 1], ys[0], ys[c.n - 1], zs[0], zs[c.n - 1]);
        return new float[]{xs[hi] - xs[lo], ys[hi] - ys[lo], zs[hi] - zs[lo],
                Math.max(Math.max(xs[hi] - xs[lo], ys[hi] - ys[lo]), zs[hi] - zs[lo])};
    }

    private static float maxOf(float[] b) {
        return Math.max(Math.max(b[0], b[1]), b[2]);
    }

    private static String fmt(float[] b) {
        return String.format(Locale.US, "%.2f × %.2f × %.2f 米", b[0], b[1], b[2]);
    }

    private static void printPoses(ArrayList<float[]> p, Keyframes kf) {
        for (int i = 0; i < kf.size(); i++) {
            final float[] T = kf.poseAt(i);
            System.out.printf(Locale.US, "    关键帧%2d 帧%3d  p=(%6.2f,%6.2f,%6.2f)%n",
                    i, kf.frameAt(i), T[3], T[7], T[11]);
        }
    }

    /** 旋转先验的 σ（弧度）：陀螺积分的可信度。v9 实测 21 s 内 2.1°、24 s 内 3.0° ⇒ 取 3°。 */
    static final float SIG_ROT_PRIOR = (float) Math.toRadians(3.0);
    /** 链边平移 σ（米）：相邻关键帧（隔 9 帧，真实位移 ~0.1 m，ICP 每帧被夹在 5 cm）。 */
    static final float SIG_CHAIN_T = Float.parseFloat(System.getProperty("dsh.chainSigT", "0.05"));
    /** 回环边平移 σ（米）、旋转 σ（弧度）。 */
    static final float SIG_LOOP_T = Float.parseFloat(System.getProperty("dsh.loopSigT", "0.06"));
    static final float SIG_LOOP_R = (float) Math.toRadians(
            Double.parseDouble(System.getProperty("dsh.loopSigR", "2.0")));

    /** 旋转向量（相机系，rad）→ 3×3（Rodrigues）。 */
    static float[] exp3(double wx, double wy, double wz) {
        final double th2 = wx * wx + wy * wy + wz * wz;
        final double a, b;
        if (th2 < 1e-12) { a = 1.0; b = 0.5; }
        else {
            final double th = Math.sqrt(th2);
            a = Math.sin(th) / th;
            b = (1.0 - Math.cos(th)) / th2;
        }
        final double xx = wx * wx, yy = wy * wy, zz = wz * wz;
        final double xy = wx * wy, xz = wx * wz, yz = wy * wz;
        return new float[]{
                (float) (1 - b * (yy + zz)), (float) (-a * wz + b * xy), (float) (a * wy + b * xz),
                (float) (a * wz + b * xy), (float) (1 - b * (xx + zz)), (float) (-a * wx + b * yz),
                (float) (-a * wy + b * xz), (float) (a * wx + b * yz), (float) (1 - b * (xx + yy))};
    }

    /** imu.csv 里含重力加速度计的均值（ax,ay,az 三列）。空/NaN 返回 {0,9.81,0}。 */
    static double[] accelMean(File f) {
        double sx = 0, sy = 0, sz = 0;
        int m = 0;
        try (BufferedReader r = new BufferedReader(new FileReader(f))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length < 10) continue;
                if ("NaN".equals(c[7]) || c[7].isEmpty()) continue;
                try {
                    sx += Double.parseDouble(c[7]);
                    sy += Double.parseDouble(c[8]);
                    sz += Double.parseDouble(c[9]);
                    m++;
                } catch (NumberFormatException ignore) { }
            }
        } catch (Exception ignore) { }
        if (m == 0) return new double[]{0, 9.81, 0};
        return new double[]{sx / m, sy / m, sz / m};
    }

    private static void fillRgb(byte[] gray, int k, int n, int[] rgb) {
        final int base = k * n * n;
        for (int i = 0; i < n * n; i++) {
            final int v = (base + i < gray.length) ? (gray[base + i] & 0xff) : 0;
            rgb[i] = 0xff000000 | (v << 16) | (v << 8) | v;
        }
    }
}
