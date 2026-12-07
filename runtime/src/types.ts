// Shared names used across the runtime.

/** How a character fights and flies: picks the 4-hit sword combo, its animation cuts, and the flight. */
export type FightingStyle = 'fire' | 'water' | 'earth' | 'air'

/** The sword strike shapes a combo hit can use. */
export type StrikeKind =
  | 'overhead'
  | 'diagonal'
  | 'reverse'
  | 'horizontal'
  | 'backhand'
  | 'thrust'
  | 'rising'
  | 'slam'
  | 'spin'
  | 'sweep'

/** What Character Forge writes next to each model (characters/<id>.json). */
export interface CharacterMeta {
  name: string
  id: string
  /** Model file, relative to this JSON file. */
  model: string
  /** Shared animation file, relative to this JSON file. */
  animations: string
  /** Standing height in metres (the model is built at 1.85 and scaled to this). */
  height: number
  fightingStyle: FightingStyle
  /** 'makehuman': the model keeps its own bone lengths (play only rotations, hips scaled by hipScale). */
  rig?: 'makehuman'
  hipScale?: number
  /** Simplified copy for far-away characters (same skeleton), relative to this file. */
  lod?: string
  /** Height the model was built at, if not the standard 1.85 m. */
  builtHeight?: number
  /** The full recipe the model was built from (newer builds only). */
  recipe?: Record<string, any>
}
