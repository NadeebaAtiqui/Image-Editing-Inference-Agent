/*
 * Edit Agent: Photoshop UXP panel.
 *
 * Sends the active document's file path and the user's instruction to
 * the local agent server (src/server.py), then either shows the
 * agent's clarification question or applies the returned edit command.
 *
 * Every edit is non-destructive (new layers, adjustment layers, or a
 * stamped copy) except crop, and is grouped into a single history
 * step so one Ctrl+Z undoes it.
 */

const { app, core, action, imaging } = require("photoshop");
const { batchPlay } = action;

const SERVER = "http://127.0.0.1:8765";

const SUPPORTED_EXTENSIONS = [
    "jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"
];

// When the agent asks a question, the answer is appended to the
// original instruction ("recolor the man on the left" + "blue").
let pendingInstruction = null;

const $ = (id) => document.getElementById(id);

function log(...args) {
    console.log("[EditAgent]", ...args);
}

// Photoshop sometimes throws plain objects or numbers instead of Errors
function describeError(error) {
    if (error === undefined || error === null) return "unknown error";
    if (typeof error === "string") return error;
    if (error.message) return error.message;

    try {
        const json = JSON.stringify(error);
        if (json && json !== "{}") return json;
    } catch (_) { /* fall through */ }

    return String(error);
}

let currentStep = "starting";

function step(name) {
    currentStep = name;
    log("Step:", name);
}

function setStatus(text, kind = "") {
    const el = $("status");
    el.textContent = text;
    el.className = kind;
}

function setDetails(text) {
    $("details").textContent = text || "";
}

function showQuestion(text) {
    const el = $("question");

    if (text) {
        el.textContent = `Agent asks: ${text}`;
        el.style.display = "block";
    } else {
        el.textContent = "";
        el.style.display = "none";
    }
}

function resetConversation() {
    pendingInstruction = null;
    showQuestion(null);
    setStatus("");
    setDetails("");
    $("instruction").value = "";
}

/* ------------------------------------------------------------------ */
/* Server                                                              */
/* ------------------------------------------------------------------ */

async function checkServer() {
    try {
        const response = await fetch(`${SERVER}/health`);
        const health = await response.json();

        $("server").textContent = health.models_loaded
            ? "Server: ready"
            : "Server: loading models";
        $("server").className = "ok";
        return true;
    } catch (error) {
        log("Server check failed:", error.message);
        $("server").textContent = "Server: not running";
        $("server").className = "error";
        return false;
    }
}

async function requestCommand(imagePath, instruction) {
    const response = await fetch(`${SERVER}/infer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            image_path: imagePath,
            instruction: instruction,
            include_mask_data: true
        })
    });

    const command = await response.json();

    if (!response.ok) {
        throw new Error(command.error || `Server error ${response.status}`);
    }

    return command;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

const BASE64 =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

function decodeBase64(text) {
    const lookup = new Uint8Array(256);
    for (let i = 0; i < BASE64.length; i++) {
        lookup[BASE64.charCodeAt(i)] = i;
    }

    const clean = text.replace(/[^A-Za-z0-9+/]/g, "");
    const padding = text.endsWith("==") ? 2 : text.endsWith("=") ? 1 : 0;
    const length = Math.floor(clean.length * 3 / 4) - (padding && clean.length % 4 === 0 ? padding : 0);
    const bytes = new Uint8Array(Math.floor(clean.length * 3 / 4));

    let p = 0;
    for (let i = 0; i < clean.length; i += 4) {
        const a = lookup[clean.charCodeAt(i)];
        const b = lookup[clean.charCodeAt(i + 1)];
        const c = lookup[clean.charCodeAt(i + 2)];
        const d = lookup[clean.charCodeAt(i + 3)];

        bytes[p++] = (a << 2) | (b >> 4);
        bytes[p++] = ((b & 15) << 4) | (c >> 2);
        bytes[p++] = ((c & 3) << 6) | d;
    }

    return bytes.subarray(0, Math.min(length, bytes.length));
}

function hexToRgb(hex) {
    const value = parseInt(hex.replace("#", ""), 16);
    return {
        red: (value >> 16) & 255,
        green: (value >> 8) & 255,
        blue: value & 255
    };
}

const px = (value) => ({ _unit: "pixelsUnit", _value: value });
const pct = (value) => ({ _unit: "percentUnit", _value: value });
const CURRENT_LAYER = { _ref: "layer", _enum: "ordinal", _value: "targetEnum" };

async function play(descriptor, stepName) {
    step(stepName);

    try {
        const result = await batchPlay([descriptor], {});

        if (result && result[0] && result[0]._obj === "error") {
            throw new Error(result[0].message || "Photoshop returned an error");
        }

        return result;
    } catch (error) {
        throw new Error(`${stepName} failed: ${describeError(error)}`);
    }
}

async function selectTopLayer() {
    await play({
        _obj: "select",
        _target: [{ _ref: "layer", _enum: "ordinal", _value: "front" }],
        makeVisible: false
    }, "Selecting the top layer");
}

async function selectLayerById(id) {
    await play({
        _obj: "select",
        _target: [{ _ref: "layer", _id: id }],
        makeVisible: false
    }, "Selecting a layer");
}

async function renameCurrentLayer(name) {
    await play({
        _obj: "set",
        _target: [CURRENT_LAYER],
        to: { _obj: "layer", name: name }
    }, "Renaming the layer");
}

function activeLayerId(doc) {
    return doc.activeLayers[0].id;
}

async function stampVisible(doc, name) {
    /*
     * A merged copy of everything visible, placed on top, so edits never
     * touch the original layers. "Merge Visible" needs at least two
     * visible layers; a freshly opened JPG has only its Background
     * layer, so in that case the single layer is duplicated instead.
     */
    await selectTopLayer();

    if (doc.layers.length > 1) {
        try {
            await play(
                { _obj: "mergeVisible", duplicate: true },
                "Stamping visible layers"
            );
            await renameCurrentLayer(name);
            return;
        } catch (error) {
            log("Merge Visible unavailable, duplicating instead:",
                describeError(error));
        }
    }

    await play({
        _obj: "duplicate",
        _target: [CURRENT_LAYER],
        name: name,
        version: 5
    }, "Duplicating the layer");

    await renameCurrentLayer(name);
}

async function deselect() {
    await play({
        _obj: "set",
        _target: [{ _ref: "channel", _property: "selection" }],
        to: { _enum: "ordinal", _value: "none" }
    }, "Deselecting");
}

async function selectTarget(doc, command) {
    const target = command.target;
    const maskData = target.mask_data;

    if (maskData) {
        step("Turning the mask into a selection");

        try {
            const bytes = decodeBase64(maskData.data);
            const imageData = await imaging.createImageDataFromBuffer(bytes, {
                width: maskData.width,
                height: maskData.height,
                components: 1,
                chunky: true,
                colorProfile: "Gray Gamma 2.2",
                colorSpace: "Grayscale"
            });

            await imaging.putSelection({
                documentID: doc.id,
                imageData: imageData
            });

            imageData.dispose();
            log("Selection set from mask");
            return "mask";
        } catch (error) {
            log("Mask selection failed, using the box instead:", error);
        }
    }

    const box = target.box;

    await play({
        _obj: "set",
        _target: [{ _ref: "channel", _property: "selection" }],
        to: {
            _obj: "rectangle",
            top: px(box.y),
            left: px(box.x),
            bottom: px(box.y + box.height),
            right: px(box.x + box.width)
        }
    }, "Selecting the target box");

    return "box";
}

async function expandSelection(pixels) {
    if (!pixels) return;

    await play({
        _obj: "expand",
        by: px(pixels),
        selectionModifyEffectAtCanvasBounds: false
    }, "Expanding the selection");
}

async function contentAwareFill() {
    await play({
        _obj: "fill",
        using: { _enum: "fillContents", _value: "contentAware" },
        contentAwareColorAdaptationFill: true,
        opacity: pct(100),
        mode: { _enum: "blendMode", _value: "normal" }
    }, "Content-aware fill");
}

/* ------------------------------------------------------------------ */
/* Edit operations                                                     */
/* ------------------------------------------------------------------ */

async function applyRemove(doc, command, label) {
    await stampVisible(doc, `Agent: remove ${label}`);
    await selectTarget(doc, command);
    await expandSelection(command.parameters.expand_px);
    await contentAwareFill();
}

async function applyBrightness(doc, command, label) {
    await selectTopLayer();
    await selectTarget(doc, command);

    // Adjustment layer; the active selection becomes its mask
    await play({
        _obj: "make",
        _target: [{ _ref: "adjustmentLayer" }],
        using: {
            _obj: "adjustmentLayer",
            type: {
                _obj: "brightnessEvent",
                brightness: command.parameters.brightness,
                center: 0,
                useLegacy: false
            }
        }
    }, "Creating the brightness adjustment");

    await renameCurrentLayer(`Agent: ${command.action} ${label}`);
}

async function applyFilter(doc, command, label, descriptor, stepName) {
    await stampVisible(doc, `Agent: ${command.action} ${label}`);
    await selectTarget(doc, command);
    await play(descriptor, stepName);
}

async function applyRecolor(doc, command, label) {
    const rgb = hexToRgb(command.parameters.hex);

    await selectTopLayer();
    await selectTarget(doc, command);

    // Solid color layer masked by the selection, in Color blend mode:
    // keeps the object's shading but changes its hue
    await play({
        _obj: "make",
        _target: [{ _ref: "contentLayer" }],
        using: {
            _obj: "contentLayer",
            type: {
                _obj: "solidColorLayer",
                color: {
                    _obj: "RGBColor",
                    red: rgb.red,
                    grain: rgb.green,
                    blue: rgb.blue
                }
            }
        }
    }, "Creating the color layer");

    await play({
        _obj: "set",
        _target: [CURRENT_LAYER],
        to: { _obj: "layer", mode: { _enum: "blendMode", _value: "color" } }
    }, "Setting the Color blend mode");

    await renameCurrentLayer(`Agent: recolor ${label} ${command.parameters.color}`);
}

async function liftObject(doc, command, label) {
    /*
     * For move and resize: copies the object to its own layer and fills
     * the hole it leaves behind, so the result has no duplicate.
     *   1. stamp the visible image
     *   2. copy the masked object to a new layer
     *   3. content-aware fill the object's area on the stamp
     *   4. leave the object layer selected, above the filled stamp
     */
    await stampVisible(doc, `Agent: background for ${label}`);
    const backgroundId = activeLayerId(doc);

    await selectTarget(doc, command);
    await play({ _obj: "copyToLayer" }, "Copying the object to a new layer");
    await renameCurrentLayer(`Agent: ${label}`);
    const objectId = activeLayerId(doc);

    await selectLayerById(backgroundId);
    await selectTarget(doc, command);
    await expandSelection(6);
    await contentAwareFill();
    await deselect();

    await selectLayerById(objectId);
}

async function applyResize(doc, command, label) {
    await liftObject(doc, command, label);

    const percent = command.parameters.scale * 100;

    await play({
        _obj: "transform",
        _target: [CURRENT_LAYER],
        freeTransformCenterState: {
            _enum: "quadCenterState",
            _value: "QCSAverage"
        },
        width: pct(percent),
        height: pct(percent),
        interfaceIconFrameDimmed: {
            _enum: "interpolationType",
            _value: "bicubic"
        }
    }, "Scaling the object");
}

async function applyMove(doc, command, label) {
    await liftObject(doc, command, label);

    const box = command.target.box;
    const distance = command.parameters.distance_px;
    let dx = 0;
    let dy = 0;

    switch (command.parameters.direction) {
        case "left": dx = -distance; break;
        case "right": dx = distance; break;
        case "up": dy = -distance; break;
        case "down": dy = distance; break;
        case "center":
            dx = command.image.width / 2 - (box.x + box.width / 2);
            dy = command.image.height / 2 - (box.y + box.height / 2);
            break;
    }

    await play({
        _obj: "move",
        _target: [CURRENT_LAYER],
        to: { _obj: "offset", horizontal: px(dx), vertical: px(dy) }
    }, "Moving the object");
}

async function applyCrop(doc, command) {
    const box = command.parameters.box;

    await deselect();
    step("Cropping");
    await doc.crop({
        left: box.x,
        top: box.y,
        right: box.x + box.width,
        bottom: box.y + box.height
    });
}

async function applyCommand(executionContext, doc, command) {
    const label = command.target.label;
    const historyName = `Agent: ${command.action} ${label}`;

    step("Starting a history step");
    const suspension = await executionContext.hostControl.suspendHistory({
        documentID: doc.id,
        name: historyName
    });

    let committed = false;

    try {
        const p = command.parameters;

        switch (command.action) {
            case "remove":
                await applyRemove(doc, command, label);
                break;
            case "brighten":
            case "darken":
                await applyBrightness(doc, command, label);
                break;
            case "blur":
                await applyFilter(doc, command, label, {
                    _obj: "gaussianBlur",
                    radius: px(p.radius_px)
                }, "Gaussian blur");
                break;
            case "sharpen":
                await applyFilter(doc, command, label, {
                    _obj: "unsharpMask",
                    amount: pct(p.amount_percent),
                    radius: px(p.radius_px),
                    threshold: p.threshold
                }, "Unsharp mask");
                break;
            case "recolor":
                await applyRecolor(doc, command, label);
                break;
            case "resize":
                await applyResize(doc, command, label);
                break;
            case "move":
                await applyMove(doc, command, label);
                break;
            case "crop":
                await applyCrop(doc, command);
                break;
            default:
                throw new Error(`Unsupported action: ${command.action}`);
        }

        await deselect();
        committed = true;
    } finally {
        // On failure, discard the partial edit
        await executionContext.hostControl.resumeHistory(suspension, committed);
    }
}

/* ------------------------------------------------------------------ */
/* Main flow                                                           */
/* ------------------------------------------------------------------ */

function documentProblem(doc) {
    if (!doc) {
        return "Open an image first.";
    }

    const path = doc.path;

    if (!path) {
        return "Save the document first; the agent reads the image file.";
    }

    const extension = path.split(".").pop().toLowerCase();

    if (!SUPPORTED_EXTENSIONS.includes(extension)) {
        return `The agent can read ${SUPPORTED_EXTENSIONS.join(", ")} files. ` +
               "Save a copy in one of these formats and open it.";
    }

    if (!doc.saved) {
        return "Save the document first, so the agent sees your latest changes.";
    }

    return null;
}

async function run() {
    const input = $("instruction").value.trim();

    if (!input) {
        setStatus("Type an instruction first.", "error");
        return;
    }

    const doc = app.activeDocument;
    const problem = documentProblem(doc);

    if (problem) {
        setStatus(problem, "error");
        return;
    }

    if (!(await checkServer())) {
        setStatus(
            "The agent server isn't running. In PowerShell, from src/, run:\n" +
            "python server.py",
            "error"
        );
        return;
    }

    const instruction = pendingInstruction
        ? `${pendingInstruction} ${input}`
        : input;

    $("run").disabled = true;
    setStatus("Thinking... (the first request on an image can take a while)");
    setDetails("");

    try {
        step("Asking the agent server");
        const command = await requestCommand(doc.path, instruction);
        log("Command:", command);

        if (command.status === "clarification_required") {
            pendingInstruction = instruction;
            showQuestion(command.clarification);
            setStatus("Type your answer and press Run.");
            $("instruction").value = "";
            return;
        }

        pendingInstruction = null;
        showQuestion(null);

        const docWidth = Math.round(Number(doc.width));
        const docHeight = Math.round(Number(doc.height));

        if (docWidth !== command.image.width || docHeight !== command.image.height) {
            throw new Error(
                `The document is ${docWidth}x${docHeight} px but the file on ` +
                `disk is ${command.image.width}x${command.image.height} px. ` +
                "Save the document and try again."
            );
        }

        setStatus(`Applying: ${command.action} ${command.target.label}...`);
        step("Starting the Photoshop edit");

        await core.executeAsModal(
            (executionContext) => applyCommand(executionContext, doc, command),
            { commandName: `Edit Agent: ${command.action}` }
        );

        const confidence = command.confidence;
        setStatus(`Done: ${command.action} ${command.target.label}. ` +
                  "Ctrl+Z undoes it.", "ok");
        setDetails(
            `Action confidence: ${(confidence.action * 100).toFixed(0)}%\n` +
            `Target confidence: ${(confidence.target * 100).toFixed(0)}%\n` +
            `Parameters: ${JSON.stringify(command.parameters)}\n` +
            `Agent time: ${command.timing_s} s`
        );
        $("instruction").value = "";

    } catch (error) {
        log("Error during step:", currentStep, error);
        setStatus(
            `Error (${currentStep}): ${describeError(error)}`,
            "error"
        );
    } finally {
        $("run").disabled = false;
    }
}

$("run").addEventListener("click", run);
$("reset").addEventListener("click", resetConversation);

$("instruction").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        run();
    }
});

checkServer();