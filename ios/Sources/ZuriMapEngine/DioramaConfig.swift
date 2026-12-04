import Foundation

/// Every colour the diorama may use. The palette atlas holds each swatch twice: the base colour and a
/// darker "ambient occlusion" copy used on the lowest band of walls.
public nonisolated enum DioramaSwatch: Int, CaseIterable, Sendable {
    // Plaster walls
    case whitewash, cream, ochre, sunflower, coral, skyBlue, mint, terracottaWall
    case brick, sage, dustyRose, slateWall, paleYellow, slipwayBlue
    case hotelTeal, deltaStone, muralBlue, tileClay, coralStone
    // Roofs
    case roofTeal, roofRust, roofSlate, roofGreen, roofTerracotta, roofConcrete
    // Trim, caps and openings
    case trimWhite, capTerracotta, capCharcoal, glass, frame, shutterGreen, shutterBlue, doorWood, carvedWood
    case metalCharcoal, gateGreen, gateBlue
    // Roof furniture
    case tankBlack, tankBlue, dishWhite, solarNavy
    // Ground, roads and water (`painted` samples the tile's ground image instead of a palette colour)
    case grass, courtyard, deck, earth, seabed, sea, painted
    case wetSand, dampStone, algaeStone, rockWarm, rockGrey, rockPale, seaweed
    case asphalt, roadEarth, pavement, kerb, marking, crossing, parkEdge
    case stopRed, signPost
    // Landscaping
    case hedge, leafOlive, leafBright, cypress, flowerPink, flowerYellow, flowerRed, flowerWhite, soil
    // Amenities: lawns, pitches, paving, courts, pools, piers, play equipment
    case lawn, pitchGreen, paving, concrete, courtBlue, courtLine, poolBlue, poolCoping, pierWood, glassPale
    case goalWhite, mastGrey, rubberRed, bronze, domeGreen
    // Vegetation
    case leafDark, leafMid, leafLight, flamboyant, trunk, palmTrunk, bougainvilleaMagenta, bougainvilleaOrange, coconut
    // Vehicles, boats and stalls
    case bajajiBlue, bajajiRed, bajajiYellow, tyre, dalaWhite, signRed, signYellow, signGreen, signBlue, signOrange
    case carSilver, carRed, carWhite, hullWood, deckWood, sailCream
    case canopyRed, canopyYellow, canopyBlue, canopyGreen, lampPole
    // Emissive (night) colours
    case windowGlow, lampGlow, kioskGlow, shopGlow
    case naturalEarth, seaCliffRoof
    // Dar district styles (skyline research): stone-coated/painted mabati roofs, Kisutu renders and trim
    case roofMaroon, roofCharcoal, mabatiGrey, salmonRender, paleBlueRender, kisutuTeal

    /// Fixed palette. Never random RGB.
    public static let defaultPalette: [DioramaSwatch: UInt32] = [
        .whitewash: 0xF4EFE7, .cream: 0xF1E2C4, .ochre: 0xD8A46A, .sunflower: 0xF0C46A,
        .coral: 0xE8A08C, .skyBlue: 0x9FC4DD, .mint: 0xA9D4BC, .terracottaWall: 0xB9674C,
        .brick: 0xB4624A, .sage: 0xB9C7A6, .dustyRose: 0xE2B4A6, .slateWall: 0x8E9BB3, .paleYellow: 0xF2DDA4, .slipwayBlue: 0x8DBFD6,
        .hotelTeal: 0x418D98, .deltaStone: 0xB7B6AC, .muralBlue: 0x216391,
        .tileClay: 0x7E2F2B, .coralStone: 0xB6A485,
        .roofTeal: 0x3A7F8C, .roofRust: 0xA9472E, .roofSlate: 0x4A5E8E, .roofGreen: 0x3F7D4A,
        .roofTerracotta: 0xC0603C, .roofConcrete: 0xC9C2B6,
        .trimWhite: 0xFAF7F0, .capTerracotta: 0xB5573A, .capCharcoal: 0x3B3A3D, .glass: 0x2C3440,
        .frame: 0xE9E4DA, .shutterGreen: 0x3E7A5A, .shutterBlue: 0x3C6E9E, .doorWood: 0x6B4126,
        .carvedWood: 0x4E2E1A, .metalCharcoal: 0x2E2F33, .gateGreen: 0x2F5E46, .gateBlue: 0x2D5785,
        .tankBlack: 0x232427, .tankBlue: 0x2B5FA8, .dishWhite: 0xECECEC, .solarNavy: 0x1F2E4E,
        .grass: 0x83AD32, .courtyard: 0xE7D9C6, .deck: 0xB98E62, .earth: 0xE3D3B2, .seabed: 0xB7A77F, .sea: 0x2E8FA3, .painted: 0xFFFFFF,
        .naturalEarth: 0xB3987A, .seaCliffRoof: 0x665A55,
        .roofMaroon: 0x7B2D26, .roofCharcoal: 0x3E3E40, .mabatiGrey: 0x9AA0A3,
        .salmonRender: 0xD9967A, .paleBlueRender: 0xB9C6CF, .kisutuTeal: 0x2E8A9A,
        .wetSand: 0xB7A77F, .dampStone: 0x817866, .algaeStone: 0x667B62,
        .rockWarm: 0xB6A485, .rockGrey: 0x8E9188, .rockPale: 0xC9C2B6, .seaweed: 0x6B7352,
        .asphalt: 0x5C4A58, .roadEarth: 0xC19466, .pavement: 0xEBDCD2, .kerb: 0xF6EFE8, .marking: 0xFAF4E8, .crossing: 0xFFFBF2, .parkEdge: 0xD9CBB4,
        .stopRed: 0xC8352E, .signPost: 0x8A8F96,
        .hedge: 0x608D2D, .leafOlive: 0x728C32, .leafBright: 0xA0C143, .cypress: 0x3B7042,
        .flowerPink: 0xE86FA8, .flowerYellow: 0xF4CC45, .flowerRed: 0xE0453A, .flowerWhite: 0xFBF6EC, .soil: 0x7A5A42,
        .lawn: 0x94BC3B, .pitchGreen: 0x5FA24A, .paving: 0xD9CFC0, .concrete: 0xC9C2B6, .courtBlue: 0x2F6FB5, .courtLine: 0xF7F7F2,
        .poolBlue: 0x4FC3D9, .poolCoping: 0xF2EEE6, .pierWood: 0xA67B4F, .glassPale: 0xBFD9E6,
        .goalWhite: 0xFAFAFA, .mastGrey: 0x9DA3AA, .rubberRed: 0xC8584A, .bronze: 0x7A5A33, .domeGreen: 0x2F8F5B,
        .leafDark: 0x426522, .leafMid: 0x79A42E, .leafLight: 0xA8CA49, .flamboyant: 0xE2502A,
        .trunk: 0x805033, .palmTrunk: 0x8C7458, .bougainvilleaMagenta: 0xC8337E,
        .bougainvilleaOrange: 0xF07C3A, .coconut: 0x7A5A2C,
        .bajajiBlue: 0x2E6FBF, .bajajiRed: 0xC83A32, .bajajiYellow: 0xF2C230, .tyre: 0x1E1E20,
        .dalaWhite: 0xF4F2EC, .signRed: 0xD8392B, .signYellow: 0xF4C430, .signGreen: 0x2E9B57,
        .signBlue: 0x2D6CC0, .signOrange: 0xF08A24, .carSilver: 0xB8BEC6, .carRed: 0xB93A33,
        .carWhite: 0xEDEDE8, .hullWood: 0x7A4E2C, .deckWood: 0xB48A5E, .sailCream: 0xF2E8D2,
        .canopyRed: 0xD9443A, .canopyYellow: 0xF2B630, .canopyBlue: 0x2F7EC4, .canopyGreen: 0x3E9A5C,
        .lampPole: 0x3A3B40,
        .windowGlow: 0xFFA526, .lampGlow: 0xFFC860, .kioskGlow: 0xFFAA3A, .shopGlow: 0xFFB650,
    ]
}

/// The separately toggleable models each tile is split into.
public nonisolated enum DioramaCategory: String, CaseIterable, Codable, Sendable {
    case ground, water, roads, buildings, walls, vegetation, props, windowGlow, propGlow, shorelineDebug

    /// Emissive categories are drawn unlit and only at dusk/night.
    public var isEmissive: Bool { self == .windowGlow || self == .propGlow }
}

public nonisolated enum DioramaTimeOfDay: String, CaseIterable, Identifiable, Sendable {
    case day, night
    public var id: String { rawValue }
    /// Map-style light presets collapse onto the two diorama looks: dusk and night are night.
    public static func from(preset: String) -> DioramaTimeOfDay { preset == "night" || preset == "dusk" ? .night : .day }
    /// Mapbox Standard `lightPreset` value.
    public var lightPreset: String { rawValue }
    public var emissiveStrength: Double {
        switch self {
        case .day: 0
        case .night: 1
        }
    }
    public var showsLights: Bool { self != .day }
    /// Index used by the shader to pick its sky/sun preset.
    public var shaderIndex: Float {
        switch self {
        case .day: 0
        case .night: 2
        }
    }
}

/// A real light source the shader evaluates per pixel: a lamp head, a lit kiosk, a doorway.
public nonisolated struct DioramaLight: Sendable {
    public var position: DV3
    public var color: SIMD3<Float>
    public var radius: Double
    public var intensity: Float
    public init(position: DV3, color: SIMD3<Float>, radius: Double, intensity: Float) { self.position = position; self.color = color; self.radius = radius; self.intensity = intensity }
}

/// Hand-tuned materials for secondary mapped buildings. Bespoke hotels bypass these generic rules.
/// Keyed by OSM way id.
public nonisolated struct DioramaBuildingOverride: Sendable {
    public var wallColor: DioramaSwatch? = nil
    public var roofColor: DioramaSwatch? = nil
    /// nil keeps the generator's own choice.
    public var flatRoof: Bool? = nil
    public init(wallColor: DioramaSwatch? = nil, roofColor: DioramaSwatch? = nil, flatRoof: Bool? = nil) { self.wallColor = wallColor; self.roofColor = roofColor; self.flatRoof = flatRoof }
}

/// One place to tune the whole look without touching generation code.
public nonisolated struct DioramaConfig: Sendable {
    /// Clay rendering (2026-10-12 direction): rounded low-poly geometry lit by the shader alone.
    /// Nothing is sampled from a stored image: no per-tile ground raster (1024–4096 px), no
    /// building-material layers, no microdetail grain, no baked grade field, no screen-space
    /// occlusion pass. Natural ground, asphalt, plaster and roofs are procedural in the fragment;
    /// roads, pavements and lane paint stay exact vector layers. Pieces and packages decoded under
    /// this flag skip their ground image entirely (never read, never uploaded, never mipmapped).
    public static let clayRendering = true
    /// Shader facades (2026-10-12): a building wall is one quad per footprint edge. Windows, doors,
    /// shopfronts, galleries, curtain-wall grids, floor lines, plinths and rounded vertical corners
    /// are drawn by the fragment shader from the wall's own coordinates (`DioramaFacade`), with
    /// parallax reveals instead of modelled recesses. Replaces 7-16 quads per window per floor.
    public static let shaderFacades = true
    /// Floating 3D building nameplates (`DioramaLabelRenderer`). Off: the renderer is never built,
    /// its plate atlas never rasterised or budgeted and its draw never encoded. The component is
    /// kept intact for a later, redesigned label system.
    public static let buildingLabels = false
    /// Bump to invalidate every cached tile.
    public var generatorVersion: Int = 44
    /// Reuse full-detail architectural primitives without changing their tessellation.
    public var instancesArchitecture: Bool = true
    /// Drape the plate/ground overlays over the bundled height snapshot used by roads and foundations.
    public var usesElevation: Bool = true
    /// Vertical scale of the bundled snapshot (1 = real metres). The basemap's own terrain is switched
    /// off while the diorama is shown, so this relief is the only landform on screen.
    public var terrainRelief: Double = 0.75
    /// Tiles share a continuous elevation field; boundaries are not valleys.
    public var terrainEdgeEase: Double = 0
    /// Side of the painted ground image (pixels). With `vectorFinishes` the raster only carries natural
    /// ground (grass, lawn, sand, soil); 1024 over a ~611 m tile is about 60 cm per pixel, softened by
    /// the shader's organic boundary warp. Roads, pavements, paving and car parks are exact vector
    /// layers at any zoom. Packages saved before this were 4096/2048 and stay readable.
    public var groundImageSize: Int = 1024
    public var reducedGroundImageSize: Int = 512
    /// Hard finishes as analytic vector layers instead of raster paint (compact tiles).
    public var vectorFinishes: Bool = true

    // MARK: Tile
    public var tileZoom: Int = 16
    public var minimumZoom: Double = 15.5
    /// HD from medium zoom: the tile under the camera focus plus its closest visible neighbours.
    public var fullDetailMinimumZoom: Double = 16.0
    /// The Slipway, Msasani peninsula: one z16 tile (about 600 m across) holding the Slipway complex,
    /// the DoubleTree, Slipway Villas and the bay. Data comes from the bundled `slipway_tile.json`.
    public var seedLatitude: Double = -6.7546
    public var seedLongitude: Double = 39.2734
    /// The tile stays loaded while the camera centre is within this many tiles of it.
    public var visibilityRadiusTiles: Int = 2
    /// Upper bounds that keep the mesh size predictable.
    public var maxBuildingsPerTile: Int = 450
    public var maxRoadsPerTile: Int = 160

    // MARK: Camera
    public var cameraZoom: Double = 16.6
    public var cameraPitch: Double = 58
    /// Looks north-west over the Slipway towards Msasani Bay.
    public var cameraBearing: Double = 318

    // MARK: Buildings
    public var floorHeight: Double = 3.2
    /// Mapbox fills unknown heights with ~3 m; anything at or below this counts as missing.
    public var placeholderHeight: Double = 3.1
    public var bevel: Double = 0.22
    /// Corner radius for the rounded footprint silhouette. Toy-town rounding reads from the map
    /// camera only at this scale; 0.18 m was invisible.
    public var cornerRadius: Double = 1.0
    /// Soft roof-edge bevel (metres) on flat roofs.
    public var roofBevel: Double = 0.8
    /// Scale exaggeration for designed details (windows, cornices, chimneys, rails) so they read from
    /// the map camera. 1 is metric-accurate.
    public var detailExaggeration: Double = 1.35
    /// Scale exaggeration for vegetation and street props.
    public var propExaggeration: Double = 1.2
    public var aoBandHeight: Double = 0.55
    /// Darker swatch copy for undersides; soft contact shadow now comes from screen-space occlusion.
    public var aoDarkening: Double = 0.86
    /// Per-building hue shift amplitude applied to the wall tint.
    public var hueShift: Float = 0.035

    // MARK: Post-processing
    public var ambientOcclusionStrength: Float = 0.8
    public var ambientOcclusionRadius: Float = 1.6
    public var bloomStrength: Float = 0.55
    /// Fraction of the final colour pulled towards the warm-violet grade.
    public var gradeStrength: Float = 0.035
    /// Haze per metre of distance from the eye (exponential).
    public var hazeDensity: Float = 0.00012
    public var roofOverhang: Double = 0.9
    public var roofPitchDegrees: Double = 24
    public var hipRoofShare: Double = 0.85
    /// Maximum rise of a hip roof above its eave.
    public var hipRoofMaxRise: Double = 3.4
    /// Dar roofs are mostly terracotta tile and rust-red or green corrugated iron, so most pitched roofs
    /// are warm.
    public var terracottaRoofShare: Double = 0.45
    /// Secondary complex blocks only. The two hotels and courtyard galleries bypass this generic
    /// palette override entirely through DioramaHotelGenerator.
    public var buildingOverrides: [UInt64: DioramaBuildingOverride] = [
        142_262_992: DioramaBuildingOverride(wallColor: .whitewash, roofColor: .roofConcrete, flatRoof: false),
        688_369_154: DioramaBuildingOverride(wallColor: .whitewash, roofColor: .roofRust, flatRoof: false),
        180_607_949: DioramaBuildingOverride(wallColor: .cream, roofColor: .roofConcrete, flatRoof: true),
    ]
    public var windowSpacing: Double = 3.1
    public var maxWindowsPerBuilding: Int = 40
    public var litWindowRatio: Double = 0.68
    public var verandaChance: Double = 0.85
    public var swahiliTouchChance: Double = 0.3
    public var standTankChance: Double = 0.55
    public var dishChance: Double = 0.3
    public var solarChance: Double = 0.25

    // MARK: Compound walls
    public var wallOffset: ClosedRange<Double> = 3.5...6.5
    public var wallHeight: Double = 1.7
    /// Share of compounds bounded by a clipped hedge instead of a plaster wall.
    public var hedgeFenceShare: Double = 0.4
    public var wallThickness: Double = 0.25
    public var capThickness: Double = 0.12
    public var gateWidth: Double = 3.2
    public var guardHutChance: Double = 0.25
    public var bougainvilleaChancePerMetre: Double = 0.07

    // MARK: Vegetation
    public var treesPer1000m2: Double = 4
    public var parkTreesPer1000m2: Double = 8
    public var coastPalmSpacing: Double = 14
    public var streetTreeSpacing: Double = 17

    // MARK: Roads
    public var pavementWidth: Double = 1.7
    public var kerbHeight: Double = 0.22
    public var dashLength: Double = 2.2
    public var dashGap: Double = 3.0

    // MARK: Props and lights
    public var vehiclesPerKm: Double = 16
    public var lampSpacing: Double = 30
    public var lampLightRadius: Double = 16
    /// Lights are binned into a 2D grid on the CPU so the shader only visits the few that reach a pixel.
    public var maxLights: Int = 420
    public var lightGridCells: Int = 24
    public var lightsPerCell: Int = 16
    /// Facade lights: one warm source per facade with lit windows.
    public var facadeLightIntensity: Float = 0.42

    // MARK: Landscaping
    public var hedgeChancePerStretch: Double = 0.45
    public var bushesPer1000m2: Double = 9
    public var kioskChance: Double = 0.45
    public var dhowsPerTile: Int = 4

    // MARK: Shoreline (metres, illustrative mid-tide datum, not a tidal prediction)
    /// The sea surface is the flat basemap plane, so the bay continues seamlessly past the tile edge.
    public var waterLevel: Double = 0
    public var beachWidth: Double = 12
    public var beachSlope: Double = 0.12
    public var seawallHeight: Double = 2.4
    public var seawallSubmergedDepth: Double = 0.5
    public var seawallBatter: Double = 0.12
    public var copingWidth: Double = 0.65
    public var copingHeight: Double = 0.18
    public var copingRadius: Double = 0.08
    public var rockSizeRange: ClosedRange<Double> = 0.4...1.5
    /// Rocks per square metre on the slope; also controls row spacing.
    public var rockDensity: Double = 1.6
    public var revetmentWidth: Double = 4.5
    public var deckPostSpacing: Double = 3
    public var deckThickness: Double = 0.16
    public var foamWidth: Double = 0.65
    public var shallowWaterDistance: Double = 28
    public var shorelineSampleSpacing: Double = 2
    public var shorelineFallbackDistance: Double = 15

    // MARK: Palette
    public var palette: [DioramaSwatch: UInt32] = DioramaSwatch.defaultPalette
    public var wallColors: [DioramaSwatch] = [.whitewash, .cream, .whitewash, .paleYellow, .sage, .cream]
    public var apartmentWallColors: [DioramaSwatch] = [.cream, .whitewash, .paleYellow, .whitewash, .sage]
    public var commercialWallColors: [DioramaSwatch] = [.brick, .whitewash, .cream, .ochre]
    public var apartmentAccents: [DioramaSwatch] = [.trimWhite, .trimWhite, .skyBlue, .sage]
    public var metalRoofColors: [DioramaSwatch] = [.roofRust, .roofGreen, .roofRust, .roofTeal, .roofSlate]
    public var signColors: [DioramaSwatch] = [.signRed, .signYellow, .signGreen, .signBlue, .signOrange]
    public var canopyColors: [DioramaSwatch] = [.canopyRed, .canopyYellow, .canopyBlue, .canopyGreen]

    // MARK: Map styling (Mapbox layers)
    public var sandColor: String = "#E8D5AE"
    public var waterDeepColor: String = "#17707A"
    public var waterShallowColor: String = "#3CC4C0"
    public var shoreSandColor: String = "#F3E4C2"
    public var parkColor: String = "#7FA65A"
    public var asphaltColor: String = "#4B3E4A"
    public var shoulderColor: String = "#D9BD8A"
    public var earthRoadColor: String = "#B9653A"
    public var roadLabelColor: String = "#4A2F1F"
    public var roadLabelHalo: String = "#FFF4DE"

    public static let slipway = DioramaConfig()
    public init() {}
}
