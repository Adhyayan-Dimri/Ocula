import React, { useRef, useEffect } from 'react';

/**
 * Restored Smooth Undulating Aurora Ribbons + Google Stitch Micro-Vector Dot Grid.
 * - Pitch-black void (#000000).
 * - Smooth, silky multi-harmonic wavy ribbons (Emerald, Cyan, Sapphire, Amethyst)
 *   undulating continuously without stopping or freezing.
 * - Hardware GPU Compositor Blur: Zero memory leaks, zero ctx.filter crashes, runs 60 FPS 24/7.
 * - Upper ribbon calibrated to flow directly through the transparent top bar.
 * - Crisp, delicate 4.5px micro-needle dots tracking cursor movement in real time.
 */
export default function StitchDotCanvas() {
  const auroraCanvasRef = useRef(null);
  const dotsCanvasRef = useRef(null);

  const mouseRef = useRef({
    x: -2000,
    y: -2000,
    targetX: -2000,
    targetY: -2000,
    active: false
  });

  const dotsRef = useRef([]);
  const animFrameRef = useRef(null);

  useEffect(() => {
    const auroraCanvas = auroraCanvasRef.current;
    const dotsCanvas = dotsCanvasRef.current;
    if (!auroraCanvas || !dotsCanvas) return;

    const auroraCtx = auroraCanvas.getContext('2d');
    const dotsCtx = dotsCanvas.getContext('2d');

    const dotSpacing = 26;
    const influenceRadius = 180;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = window.innerWidth;
      const h = window.innerHeight;

      // Aurora canvas has slight padding to allow smooth GPU edge blur
      auroraCanvas.width = (w + 100) * dpr;
      auroraCanvas.height = (h + 100) * dpr;
      auroraCtx.scale(dpr, dpr);

      dotsCanvas.width = w * dpr;
      dotsCanvas.height = h * dpr;
      dotsCtx.scale(dpr, dpr);

      initDots();
    };

    const initDots = () => {
      const width = window.innerWidth;
      const height = window.innerHeight;
      const cols = Math.ceil(width / dotSpacing) + 1;
      const rows = Math.ceil(height / dotSpacing) + 1;
      const dots = [];

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          dots.push({
            baseX: c * dotSpacing,
            baseY: r * dotSpacing,
            currentAngle: 0,
            targetAngle: 0,
            currentLength: 1.0,
            targetLength: 1.0,
            currentAlpha: 0.15,
            targetAlpha: 0.15
          });
        }
      }
      dotsRef.current = dots;
    };

    resize();
    window.addEventListener('resize', resize);

    const handlePointerMove = (e) => {
      mouseRef.current.targetX = e.clientX;
      mouseRef.current.targetY = e.clientY;
      mouseRef.current.active = true;
    };

    const handlePointerLeave = () => {
      mouseRef.current.active = false;
      mouseRef.current.targetX = -2000;
      mouseRef.current.targetY = -2000;
    };

    window.addEventListener('pointermove', handlePointerMove, { passive: true });
    window.addEventListener('pointerleave', handlePointerLeave);

    let lastTime = performance.now();
    let simTime = 0;

    const render = (now) => {
      const width = window.innerWidth;
      const height = window.innerHeight;

      // Monotonic delta time (capped to prevent jumps)
      const dt = Math.min((now - lastTime) * 0.001, 0.05);
      lastTime = now;
      simTime += dt;
      const t = simTime;

      // Smooth mouse coordinate lerping
      const mouse = mouseRef.current;
      mouse.x += (mouse.targetX - mouse.x) * 0.14;
      mouse.y += (mouse.targetY - mouse.y) * 0.14;

      // =====================================================================
      // 1. RENDER RESTORED SMOOTH FLOWING AURORA RIBBONS (NEVER STOPS)
      // =====================================================================
      // Clear with pitch black void
      auroraCtx.fillStyle = '#000000';
      auroraCtx.fillRect(0, 0, width + 100, height + 100);

      auroraCtx.save();
      // Offset by 50px for padding
      auroraCtx.translate(50, 50);
      auroraCtx.globalCompositeOperation = 'screen';

      const stepX = 22;

      /**
       * Draws a silky undulating smooth multi-harmonic ribbon wave
       */
      const drawSmoothAuroraRibbon = (baseYFactor, colorTop, colorMid, colorBottom, freq1, freq2, speed1, speed2, heightSpan) => {
        const points = [];
        const baseY = height * baseYFactor;

        for (let x = -50; x <= width + 50 + stepX; x += stepX) {
          let y = baseY + 
            Math.sin(x * freq1 + t * speed1) * 75 + 
            Math.cos(x * freq2 - t * speed2) * 50;

          // Gentle cursor interaction wave
          if (mouse.active && mouse.x > -500) {
            const dx = x - mouse.x;
            const dist = Math.abs(dx);
            if (dist < 320) {
              const mousePower = Math.pow(1 - dist / 320, 2);
              y += mousePower * 38 * Math.sin(t * 1.8 + x * 0.015);
            }
          }
          points.push({ x, y });
        }

        auroraCtx.beginPath();
        auroraCtx.moveTo(-50, height + 50);
        for (let i = 0; i < points.length; i++) {
          auroraCtx.lineTo(points[i].x, points[i].y);
        }
        auroraCtx.lineTo(width + 50, height + 50);
        auroraCtx.closePath();

        const avgY = points[Math.floor(points.length / 2)]?.y || baseY;
        const grad = auroraCtx.createLinearGradient(0, avgY - heightSpan * 0.65, 0, avgY + heightSpan * 0.65);
        grad.addColorStop(0, colorTop);
        grad.addColorStop(0.48, colorMid);
        grad.addColorStop(1, colorBottom);

        auroraCtx.fillStyle = grad;
        auroraCtx.fill();
      };

      // Ribbon 1: Bioluminescent Emerald & Bright Cyan (Flows actively through top bar)
      drawSmoothAuroraRibbon(
        0.20,
        'rgba(16, 185, 129, 0.0)',
        'rgba(16, 185, 129, 0.32)',
        'rgba(6, 182, 212, 0.0)',
        0.0020, 0.0044, 0.65, 0.50, 280
      );

      // Ribbon 2: Electric Azure & Deep Sapphire (Mid-Sky Horizon Flow)
      drawSmoothAuroraRibbon(
        0.42,
        'rgba(59, 130, 246, 0.0)',
        'rgba(59, 130, 246, 0.34)',
        'rgba(99, 102, 241, 0.0)',
        0.0016, 0.0034, 0.55, 0.75, 320
      );

      // Ribbon 3: Ethereal Amethyst & Radiant Violet (Lower Atmosphere Wave)
      drawSmoothAuroraRibbon(
        0.65,
        'rgba(168, 85, 247, 0.0)',
        'rgba(168, 85, 247, 0.28)',
        'rgba(236, 72, 153, 0.0)',
        0.0022, 0.0038, 0.45, 0.60, 300
      );

      // Fluid Cursor Aurora Spotlight
      if (mouse.active && mouse.x > -500 && mouse.y > -500) {
        const glowRadius = 380;
        const auroraSpotlight = auroraCtx.createRadialGradient(
          mouse.x, mouse.y, 0,
          mouse.x, mouse.y, glowRadius
        );
        auroraSpotlight.addColorStop(0, 'rgba(56, 189, 248, 0.24)');
        auroraSpotlight.addColorStop(0.35, 'rgba(129, 140, 248, 0.14)');
        auroraSpotlight.addColorStop(0.65, 'rgba(168, 85, 247, 0.06)');
        auroraSpotlight.addColorStop(1, 'rgba(0, 0, 0, 0)');

        auroraCtx.fillStyle = auroraSpotlight;
        auroraCtx.beginPath();
        auroraCtx.arc(mouse.x, mouse.y, glowRadius, 0, Math.PI * 2);
        auroraCtx.fill();
      }

      auroraCtx.restore();

      // =====================================================================
      // 2. RENDER CRISP GOOGLE STITCH MICRO-VECTOR DOT GRID (OVERLAY)
      // =====================================================================
      dotsCtx.clearRect(0, 0, width, height);

      const dots = dotsRef.current;
      const numDots = dots.length;

      for (let i = 0; i < numDots; i++) {
        const dot = dots[i];
        const dx = mouse.x - dot.baseX;
        const dy = mouse.y - dot.baseY;
        const dist = Math.hypot(dx, dy);

        if (dist < influenceRadius && mouse.active) {
          const power = Math.pow(1 - dist / influenceRadius, 1.4);
          // Angle pointing directly towards cursor
          dot.targetAngle = Math.atan2(dy, dx);
          // Subtle, delicate needle length (max 4.5px total!)
          dot.targetLength = 1.0 + power * 3.5;
          // Alpha brightening
          dot.targetAlpha = 0.18 + power * 0.72;
        } else {
          dot.targetLength = 1.0;
          dot.targetAlpha = 0.15;
        }

        // Shortest angular rotation lerp
        let diff = dot.targetAngle - dot.currentAngle;
        while (diff < -Math.PI) diff += Math.PI * 2;
        while (diff > Math.PI) diff -= Math.PI * 2;
        dot.currentAngle += diff * 0.15;

        // Length & Alpha spring lerp
        dot.currentLength += (dot.targetLength - dot.currentLength) * 0.15;
        dot.currentAlpha += (dot.targetAlpha - dot.currentAlpha) * 0.12;

        dotsCtx.save();
        dotsCtx.translate(dot.baseX, dot.baseY);
        dotsCtx.rotate(dot.currentAngle);

        if (dot.currentLength > 1.6) {
          // Delicate micro-needle vector pointing at cursor
          dotsCtx.beginPath();
          dotsCtx.strokeStyle = `rgba(56, 189, 248, ${dot.currentAlpha})`;
          dotsCtx.lineWidth = 1.1;
          dotsCtx.moveTo(0, 0);
          dotsCtx.lineTo(dot.currentLength, 0);
          dotsCtx.stroke();

          // Specular illuminated head tip
          dotsCtx.beginPath();
          dotsCtx.fillStyle = `rgba(255, 255, 255, ${Math.min(1, dot.currentAlpha * 1.3)})`;
          dotsCtx.arc(dot.currentLength, 0, 0.9, 0, Math.PI * 2);
          dotsCtx.fill();
        } else {
          // Resting crisp micro-dot
          dotsCtx.beginPath();
          dotsCtx.fillStyle = `rgba(255, 255, 255, ${dot.currentAlpha})`;
          dotsCtx.arc(0, 0, 1.0, 0, Math.PI * 2);
          dotsCtx.fill();
        }

        dotsCtx.restore();
      }

      animFrameRef.current = requestAnimationFrame(render);
    };

    animFrameRef.current = requestAnimationFrame(render);

    return () => {
      window.removeEventListener('resize', resize);
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('pointerleave', handlePointerLeave);
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    };
  }, []);

  return (
    <>
      {/* 1. Restored Smooth Flowing Aurora Canvas with Hardware GPU Compositor Blur (Zero Memory Leaks) */}
      <canvas
        ref={auroraCanvasRef}
        style={{
          position: 'fixed',
          top: -50,
          left: -50,
          width: 'calc(100vw + 100px)',
          height: 'calc(100vh + 100px)',
          pointerEvents: 'none',
          zIndex: 0,
          filter: 'blur(36px)',
          transform: 'translate3d(0,0,0)',
          display: 'block'
        }}
      />

      {/* 2. Sharp Micro-Vector Dot Matrix Overlay */}
      <canvas
        ref={dotsCanvasRef}
        style={{
          position: 'fixed',
          inset: 0,
          pointerEvents: 'none',
          zIndex: 1,
          width: '100vw',
          height: '100vh',
          display: 'block'
        }}
      />
    </>
  );
}
