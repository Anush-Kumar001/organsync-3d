import React, { useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import {
  ORGAN_LABELS,
  type OrganName,
  type OrganState,
  type PatientVitals,
  type SynergyProtocol,
  type VetoedIntervention,
} from "../types/icu";

interface OrganDigitalTwin3DProps {
  organStates: OrganState[];
  vitals: PatientVitals;
  topProtocol: SynergyProtocol | null;
  vetoedInterventions: VetoedIntervention[];
  selectedOrgan: OrganName | null;
  onSelectOrgan: (organ: OrganName | null) => void;
}

const ORGAN_POSITIONS: Record<OrganName, [number, number, number]> = {
  neuro: [0, 1.56, 0],
  pulmonary: [0, 0.78, 0.04],
  cardio: [0.06, 0.72, 0.16],
  hepatic: [-0.22, 0.24, 0.08],
  renal: [0, -0.08, -0.1],
};

function getRiskColor(risk: number): THREE.Color {
  if (risk < 0.4) return new THREE.Color("#14e8c6"); // calm cyan-emerald
  if (risk <= 0.7) return new THREE.Color("#f59e0b"); // warm amber
  return new THREE.Color("#ef4444"); // pulsing crimson-red (> 70%)
}

/** Smoothly animates camera & OrbitControls target toward selected organ */
function CameraRig({ selectedOrgan }: { selectedOrgan: OrganName | null }) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { camera } = useThree();
  const targetVec = useMemo(() => new THREE.Vector3(0, 0.55, 0), []);
  const camGoal = useMemo(() => new THREE.Vector3(0, 0.85, 4.1), []);

  useFrame((_, delta) => {
    if (selectedOrgan) {
      const [ox, oy, oz] = ORGAN_POSITIONS[selectedOrgan];
      targetVec.set(ox, oy, oz);
      camGoal.set(ox * 0.6, oy + 0.18, oz + 2.05);
    } else {
      targetVec.set(0, 0.58, 0);
      camGoal.set(0, 0.82, 4.1);
    }
    const alpha = Math.min(1, delta * 3.5);
    camera.position.lerp(camGoal, alpha);
    if (controlsRef.current) {
      controlsRef.current.target.lerp(targetVec, alpha);
      controlsRef.current.update();
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      enablePan={false}
      minDistance={1.5}
      maxDistance={6.5}
      minPolarAngle={Math.PI * 0.2}
      maxPolarAngle={Math.PI * 0.8}
    />
  );
}

/** Translucent dark-slate glass/wireframe human torso silhouette + scanline */
function TorsoSilhouette() {
  const scanRef = useRef<THREE.Mesh>(null);

  useFrame(({ clock }) => {
    if (scanRef.current) {
      const t = clock.getElapsedTime();
      scanRef.current.position.y = 0.55 + Math.sin(t * 0.9) * 1.15;
    }
  });

  const glassMat = useMemo(
    () =>
      new THREE.MeshPhysicalMaterial({
        color: "#0b1a30",
        transparent: true,
        opacity: 0.2,
        roughness: 0.25,
        metalness: 0.1,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    []
  );

  const wireMat = useMemo(
    () =>
      new THREE.MeshBasicMaterial({
        color: "#38bdf8",
        wireframe: true,
        transparent: true,
        opacity: 0.14,
        depthWrite: false,
      }),
    []
  );

  return (
    <group>
      {/* Cranium */}
      <mesh position={[0, 1.56, 0]} material={glassMat}>
        <sphereGeometry args={[0.31, 24, 24]} />
      </mesh>
      <mesh position={[0, 1.56, 0]} material={wireMat}>
        <sphereGeometry args={[0.315, 16, 16]} />
      </mesh>

      {/* Neck */}
      <mesh position={[0, 1.2, 0]} material={glassMat}>
        <cylinderGeometry args={[0.13, 0.16, 0.24, 18]} />
      </mesh>

      {/* Upper Thorax / Ribcage */}
      <mesh position={[0, 0.74, 0]} scale={[1.18, 1.0, 0.68]} material={glassMat}>
        <cylinderGeometry args={[0.56, 0.45, 0.84, 28]} />
      </mesh>
      <mesh position={[0, 0.74, 0]} scale={[1.19, 1.0, 0.69]} material={wireMat}>
        <cylinderGeometry args={[0.56, 0.45, 0.84, 18, 6]} />
      </mesh>

      {/* Abdomen / Pelvis */}
      <mesh position={[0, 0.04, 0]} scale={[1.05, 1.0, 0.65]} material={glassMat}>
        <cylinderGeometry args={[0.45, 0.48, 0.62, 24]} />
      </mesh>
      <mesh position={[0, 0.04, 0]} scale={[1.06, 1.0, 0.66]} material={wireMat}>
        <cylinderGeometry args={[0.45, 0.48, 0.62, 16, 4]} />
      </mesh>

      {/* Holographic Grid Scanline Ring */}
      <mesh ref={scanRef} rotation={[Math.PI / 2, 0, 0]}>
        <ringGeometry args={[0.56, 0.6, 48]} />
        <meshBasicMaterial
          color="#22d3ee"
          transparent
          opacity={0.45}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
    </group>
  );
}

/** Pulsing hexagonal Neuro-Symbolic Safety Shield around veto-protected organs */
function SafetyShieldRing({ position }: { position: [number, number, number] }) {
  const ringRef = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    if (!ringRef.current) return;
    const t = clock.getElapsedTime();
    ringRef.current.rotation.z = t * 0.7;
    ringRef.current.rotation.y = Math.sin(t * 0.8) * 0.35;
    const s = 1 + Math.sin(t * 4.0) * 0.07;
    ringRef.current.scale.set(s, s, s);
  });

  return (
    <mesh ref={ringRef} position={position}>
      <torusGeometry args={[0.36, 0.015, 6, 6]} />
      <meshStandardMaterial
        color="#38bdf8"
        emissive="#0ea5e9"
        emissiveIntensity={2.2}
        transparent
        opacity={0.85}
      />
    </mesh>
  );
}

/** Animated glowing CatmullRomCurve3 energy arc + traveling light particle between saved organs */
function SynergyBridge({
  from,
  to,
  phaseOffset,
}: {
  from: [number, number, number];
  to: [number, number, number];
  phaseOffset: number;
}) {
  const particleRef = useRef<THREE.Mesh>(null);

  const curve = useMemo(() => {
    const p1 = new THREE.Vector3(...from);
    const p2 = new THREE.Vector3(...to);
    const mid = p1.clone().add(p2).multiplyScalar(0.5);
    mid.z += 0.32;
    return new THREE.CatmullRomCurve3([p1, mid, p2]);
  }, [from, to]);

  const tubeGeom = useMemo(() => new THREE.TubeGeometry(curve, 32, 0.012, 8, false), [curve]);

  useFrame(({ clock }) => {
    if (!particleRef.current) return;
    const t = (clock.getElapsedTime() * 0.55 + phaseOffset) % 1;
    const pos = curve.getPointAt(t);
    particleRef.current.position.copy(pos);
  });

  return (
    <group>
      <mesh geometry={tubeGeom}>
        <meshStandardMaterial
          color="#2dd4bf"
          emissive="#14b8a6"
          emissiveIntensity={1.8}
          transparent
          opacity={0.65}
        />
      </mesh>
      <mesh ref={particleRef}>
        <sphereGeometry args={[0.032, 12, 12]} />
        <meshStandardMaterial
          color="#a5f3fc"
          emissive="#22d3ee"
          emissiveIntensity={3.2}
        />
      </mesh>
    </group>
  );
}

function OrganMeshes({
  organStates,
  vitals,
  topProtocol,
  vetoedInterventions,
  selectedOrgan,
  onSelectOrgan,
}: OrganDigitalTwin3DProps) {
  const bodyGroupRef = useRef<THREE.Group>(null);
  const lungsRef = useRef<THREE.Group>(null);
  const heartRef = useRef<THREE.Group>(null);

  const riskByOrgan = useMemo(() => {
    const map: Record<OrganName, number> = {
      pulmonary: 0.2,
      renal: 0.2,
      hepatic: 0.2,
      cardio: 0.2,
      neuro: 0.2,
    };
    for (const o of organStates) {
      map[o.name] = o.failure_risk;
    }
    return map;
  }, [organStates]);

  const savedSet = useMemo(
    () => new Set<OrganName>(topProtocol?.organs_saved ?? []),
    [topProtocol]
  );

  const vetoedOrgans = useMemo(() => {
    const set = new Set<OrganName>();
    for (const v of vetoedInterventions) {
      const lower = v.vetoed_by_organ.toLowerCase();
      (["pulmonary", "renal", "hepatic", "cardio", "neuro"] as OrganName[]).forEach(
        (org) => {
          if (lower.includes(org)) set.add(org);
        }
      );
    }
    return set;
  }, [vetoedInterventions]);

  const mats = useMemo(() => {
    const createMat = () =>
      new THREE.MeshStandardMaterial({
        color: "#14e8c6",
        emissive: "#14e8c6",
        emissiveIntensity: 0.85,
        roughness: 0.25,
        metalness: 0.2,
        transparent: true,
        opacity: 0.9,
      });
    return {
      neuro: createMat(),
      pulmonary: createMat(),
      cardio: createMat(),
      hepatic: createMat(),
      renal: createMat(),
    };
  }, []);

  useFrame(({ clock }, delta) => {
    const t = clock.getElapsedTime();

    // Gentle auto-float for torso + organs
    if (bodyGroupRef.current) {
      bodyGroupRef.current.position.y = Math.sin(t * 0.8) * 0.035;
    }

    // Lungs scale rhythmically with respiratory rate (accelerated if hypoxic)
    if (lungsRef.current) {
      const respHz = vitals.pao2_fio2_ratio < 200 ? 0.45 : 0.25;
      const breath = 1 + Math.sin(t * Math.PI * 2 * respHz) * 0.065;
      lungsRef.current.scale.set(breath, 1 + (breath - 1) * 0.6, breath);
    }

    // Heart pulses at real-time BPM
    if (heartRef.current) {
      const bpm = Math.max(40, Math.min(180, vitals.heart_rate || 78));
      const beatPhase = (t * (bpm / 60)) % 1;
      const pulse =
        1 + (beatPhase < 0.22 ? Math.sin((beatPhase / 0.22) * Math.PI) * 0.14 : 0);
      heartRef.current.scale.set(pulse, pulse, pulse);
    }

    // Smooth dynamic risk color & crimson pulse
    (["neuro", "pulmonary", "cardio", "hepatic", "renal"] as OrganName[]).forEach(
      (org) => {
        const risk = riskByOrgan[org];
        const targetColor = getRiskColor(risk);
        const mat = mats[org];
        mat.color.lerp(targetColor, Math.min(1, delta * 5));
        mat.emissive.lerp(targetColor, Math.min(1, delta * 5));
        const baseGlow = risk > 0.7 ? 1.35 + Math.sin(t * 5.0) * 0.55 : 0.85;
        mat.emissiveIntensity = selectedOrgan === org ? baseGlow + 0.6 : baseGlow;
      }
    );
  });

  // Build 3D synergy bridges connecting saved organs sequentially
  const savedList = useMemo(() => Array.from(savedSet), [savedSet]);

  return (
    <group ref={bodyGroupRef}>
      <TorsoSilhouette />

      {/* 1. Brain (Neuro) */}
      <group
        position={ORGAN_POSITIONS.neuro}
        onClick={(e) => {
          e.stopPropagation();
          onSelectOrgan("neuro");
        }}
      >
        <mesh position={[-0.08, 0, 0]} scale={[0.85, 0.9, 1.1]} material={mats.neuro}>
          <sphereGeometry args={[0.13, 20, 20]} />
        </mesh>
        <mesh position={[0.08, 0, 0]} scale={[0.85, 0.9, 1.1]} material={mats.neuro}>
          <sphereGeometry args={[0.13, 20, 20]} />
        </mesh>
      </group>

      {/* 2. Bilateral Lungs (Pulmonary) */}
      <group
        ref={lungsRef}
        position={ORGAN_POSITIONS.pulmonary}
        onClick={(e) => {
          e.stopPropagation();
          onSelectOrgan("pulmonary");
        }}
      >
        <mesh position={[-0.27, 0, 0]} scale={[0.78, 1.35, 0.72]} material={mats.pulmonary}>
          <sphereGeometry args={[0.21, 20, 20]} />
        </mesh>
        <mesh position={[0.27, 0, 0]} scale={[0.78, 1.35, 0.72]} material={mats.pulmonary}>
          <sphereGeometry args={[0.21, 20, 20]} />
        </mesh>
      </group>

      {/* 3. Heart (Cardio) */}
      <group
        ref={heartRef}
        position={ORGAN_POSITIONS.cardio}
        onClick={(e) => {
          e.stopPropagation();
          onSelectOrgan("cardio");
        }}
      >
        <mesh scale={[0.9, 1.15, 0.85]} rotation={[0.1, 0, -0.25]} material={mats.cardio}>
          <sphereGeometry args={[0.135, 20, 20]} />
        </mesh>
        <mesh position={[0, 0.11, 0]} rotation={[0, 0, 0.4]} material={mats.cardio}>
          <torusGeometry args={[0.06, 0.022, 10, 20, Math.PI]} />
        </mesh>
      </group>

      {/* 4. Liver (Hepatic) */}
      <group
        position={ORGAN_POSITIONS.hepatic}
        onClick={(e) => {
          e.stopPropagation();
          onSelectOrgan("hepatic");
        }}
      >
        <mesh scale={[1.35, 0.82, 0.8]} rotation={[0, 0, -0.2]} material={mats.hepatic}>
          <sphereGeometry args={[0.16, 20, 20]} />
        </mesh>
      </group>

      {/* 5. Bilateral Kidneys (Renal) */}
      <group
        position={ORGAN_POSITIONS.renal}
        onClick={(e) => {
          e.stopPropagation();
          onSelectOrgan("renal");
        }}
      >
        <mesh position={[-0.22, 0, 0]} scale={[0.7, 1.15, 0.65]} material={mats.renal}>
          <sphereGeometry args={[0.095, 16, 16]} />
        </mesh>
        <mesh position={[0.22, 0, 0]} scale={[0.7, 1.15, 0.65]} material={mats.renal}>
          <sphereGeometry args={[0.095, 16, 16]} />
        </mesh>
      </group>

      {/* Neuro-Symbolic Safety Shields */}
      {Array.from(vetoedOrgans).map((org) => (
        <SafetyShieldRing key={`shield-${org}`} position={ORGAN_POSITIONS[org]} />
      ))}

      {/* 3D Multi-Organ Synergy Bridges */}
      {savedList.length >= 2 &&
        savedList.slice(0, -1).map((org, idx) => (
          <SynergyBridge
            key={`bridge-${org}-${savedList[idx + 1]}`}
            from={ORGAN_POSITIONS[org]}
            to={ORGAN_POSITIONS[savedList[idx + 1]]}
            phaseOffset={idx * 0.25}
          />
        ))}

      {/* Selected Organ Floating HUD Tag */}
      {selectedOrgan && (
        <Html position={ORGAN_POSITIONS[selectedOrgan]} center distanceFactor={5}>
          <div className="pointer-events-none whitespace-nowrap rounded-md border border-cyan-400/50 bg-slate-950/90 px-2.5 py-1 text-xs font-mono text-cyan-200 shadow-lg backdrop-blur">
            {ORGAN_LABELS[selectedOrgan]} • Risk {(riskByOrgan[selectedOrgan] * 100).toFixed(0)}%
          </div>
        </Html>
      )}
    </group>
  );
}

export const OrganDigitalTwin3D: React.FC<OrganDigitalTwin3DProps> = (props) => {
  return (
    <div className="relative h-full w-full overflow-hidden rounded-2xl border border-slate-800/80 bg-gradient-to-b from-[#071124] via-[#040812] to-[#050b18]">
      {/* Top HUD Overlay */}
      <div className="pointer-events-none absolute left-4 top-4 z-10 flex items-center gap-2">
        <span className="inline-flex h-2.5 w-2.5 animate-pulse rounded-full bg-cyan-400" />
        <span className="font-mono text-xs uppercase tracking-widest text-cyan-300/90">
          Holographic Multi-Organ Digital Twin
        </span>
      </div>

      {props.selectedOrgan && (
        <button
          type="button"
          onClick={() => props.onSelectOrgan(null)}
          className="absolute right-4 top-4 z-10 rounded-lg border border-cyan-500/40 bg-slate-900/80 px-3 py-1.5 font-mono text-xs text-cyan-300 transition hover:bg-cyan-500/20"
        >
          Reset Camera
        </button>
      )}

      {/* Legend */}
      <div className="pointer-events-none absolute bottom-3 left-4 z-10 flex flex-wrap items-center gap-4 rounded-lg border border-slate-800/80 bg-slate-950/70 px-3 py-1.5 font-mono text-[11px] text-slate-300 backdrop-blur">
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-emerald-400" /> Calm (&lt;40%)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-amber-400" /> Moderate (40–70%)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-red-500" /> Critical (&gt;70%)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-cyan-400" /> Synergy Arc
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full border border-sky-400" /> Safety Veto Shield
        </span>
      </div>

      <Canvas
        camera={{ position: [0, 0.82, 4.1], fov: 42 }}
        dpr={[1, 2]}
        onPointerMissed={() => props.onSelectOrgan(null)}
      >
        <color attach="background" args={["#040812"]} />
        <ambientLight intensity={0.55} />
        <pointLight position={[3, 4, 4]} intensity={1.8} color="#38bdf8" />
        <pointLight position={[-3, -2, 3]} intensity={1.1} color="#14b8a6" />
        <OrganMeshes {...props} />
        <CameraRig selectedOrgan={props.selectedOrgan} />
      </Canvas>
    </div>
  );
};
