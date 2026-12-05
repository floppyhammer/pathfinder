package graphics.pathfinder.pathfinderdemo;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;
import android.view.GestureDetector;
import android.view.MotionEvent;
import android.view.ScaleGestureDetector;
import android.view.View;

public class PathfinderDemoActivity extends Activity {
    private PathfinderDemoRenderer mRenderer;
    private PathfinderDemoSurfaceView mContentView;
    private GestureDetector mGestureDetector;
    private ScaleGestureDetector mScaleGestureDetector;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        init();
    }

    @SuppressLint("ClickableViewAccessibility")
    private void init() {
        setContentView(R.layout.activity_pathfinder);

        mContentView = findViewById(R.id.fullscreen_content);
        mRenderer = new PathfinderDemoRenderer(this);
        mContentView.getHolder().addCallback(mRenderer);

        GestureDetector.SimpleOnGestureListener gestureListener =
                new GestureDetector.SimpleOnGestureListener() {
                    public boolean onScroll(final MotionEvent from,
                                            final MotionEvent to,
                                            final float deltaX,
                                            final float deltaY) {
                        final int x = Math.round(to.getX());
                        final int y = Math.round(to.getY());
                        PathfinderDemoRenderer.pushMouseDraggedEvent(x, y);
                        return true;
                    }

                    public boolean onDown(final MotionEvent event) {
                        final int x = Math.round(event.getX());
                        final int y = Math.round(event.getY());
                        PathfinderDemoRenderer.pushMouseDownEvent(x, y);
                        return true;
                    }
                };
        mGestureDetector = new GestureDetector(getApplicationContext(), gestureListener);

        ScaleGestureDetector.SimpleOnScaleGestureListener scaleGestureListener =
                new ScaleGestureDetector.SimpleOnScaleGestureListener() {
                    public boolean onScale(final ScaleGestureDetector detector) {
                        int focusX = Math.round(detector.getFocusX());
                        int focusY = Math.round(detector.getFocusY());
                        float factor = (detector.getScaleFactor() - 1.0f) * 0.5f;
                        PathfinderDemoRenderer.pushZoomEvent(factor, focusX, focusY);
                        return true;
                    }
                };
        mScaleGestureDetector = new ScaleGestureDetector(getApplicationContext(),
                scaleGestureListener);

        mContentView.setOnTouchListener(new View.OnTouchListener() {
            @Override
            public boolean onTouch(final View view, final MotionEvent event) {
                if (event.getActionMasked() == MotionEvent.ACTION_UP
                        || event.getActionMasked() == MotionEvent.ACTION_CANCEL) {
                    PathfinderDemoRenderer.pushMouseUpEvent();
                }
                boolean result = mScaleGestureDetector.onTouchEvent(event);
                if (!mScaleGestureDetector.isInProgress()) {
                    result = mGestureDetector.onTouchEvent(event) || result;
                }
                return result;
            }
        });
    }

    public void presentOpenSVGDialog() {
        final Intent intent = new Intent(this, PathfinderDemoFileBrowserActivity.class);
        startActivity(intent);
    }
}
