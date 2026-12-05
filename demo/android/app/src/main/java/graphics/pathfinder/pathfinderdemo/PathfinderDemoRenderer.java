package graphics.pathfinder.pathfinderdemo;

import android.os.Handler;
import android.os.HandlerThread;
import android.view.Choreographer;
import android.view.Surface;
import android.view.SurfaceHolder;

import androidx.annotation.NonNull;

import java.util.concurrent.CountDownLatch;

public class PathfinderDemoRenderer implements SurfaceHolder.Callback, Choreographer.FrameCallback {
    private final PathfinderDemoActivity mActivity;
    private HandlerThread mRenderThread;
    private Handler mRenderHandler;
    private Choreographer mChoreographer;
    private boolean mInitialized;
    private boolean mRunning;

    private static native void init(PathfinderDemoActivity activity,
                                    PathfinderDemoResourceLoader resourceLoader,
                                    Surface surface,
                                    int width,
                                    int height,
                                    float scaleFactor);

    private static native void renderFrame();

    private static native void shutdown();

    public static native void pushWindowResizedEvent(int width, int height, float scaleFactor);

    public static native void pushMouseDownEvent(int x, int y);

    public static native void pushMouseUpEvent();

    public static native void pushMouseDraggedEvent(int x, int y);

    public static native void pushZoomEvent(float scale, int centerX, int centerY);

    public static native void pushOpenSVGEvent(String path);

    static {
        System.loadLibrary("pathfinder_android_demo");
    }

    PathfinderDemoRenderer(PathfinderDemoActivity activity) {
        mActivity = activity;
    }

    private void ensureRenderThread() {
        if (mRenderThread == null) {
            mRenderThread = new HandlerThread("PathfinderRenderThread");
            mRenderThread.start();
            mRenderHandler = new Handler(mRenderThread.getLooper());
        }
    }

    @Override
    public void surfaceCreated(@NonNull SurfaceHolder holder) {
        ensureRenderThread();
    }

    @Override
    public void surfaceChanged(@NonNull SurfaceHolder holder, int format, int width, int height) {
        if (width <= 0 || height <= 0) {
            return;
        }
        ensureRenderThread();
        final Surface surface = holder.getSurface();
        final float scaleFactor = mActivity.getResources().getDisplayMetrics().density;
        mRenderHandler.post(() -> {
            if (!mInitialized) {
                init(mActivity,
                        new PathfinderDemoResourceLoader(mActivity.getAssets()),
                        surface,
                        width,
                        height,
                        scaleFactor);
                mInitialized = true;
                mRunning = true;
                mChoreographer = Choreographer.getInstance();
                mChoreographer.postFrameCallback(PathfinderDemoRenderer.this);
            } else {
                pushWindowResizedEvent(width, height, scaleFactor);
            }
        });
    }

    @Override
    public void surfaceDestroyed(@NonNull SurfaceHolder holder) {
        if (mRenderHandler == null) {
            return;
        }
        final CountDownLatch latch = new CountDownLatch(1);
        mRenderHandler.post(() -> {
            mRunning = false;
            if (mChoreographer != null) {
                mChoreographer.removeFrameCallback(PathfinderDemoRenderer.this);
                mChoreographer = null;
            }
            if (mInitialized) {
                shutdown();
                mInitialized = false;
            }
            latch.countDown();
        });
        try {
            latch.await();
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
    }

    @Override
    public void doFrame(long frameTimeNanos) {
        if (!mRunning || !mInitialized) {
            return;
        }
        renderFrame();
        if (mRunning && mChoreographer != null) {
            mChoreographer.postFrameCallback(this);
        }
    }
}
