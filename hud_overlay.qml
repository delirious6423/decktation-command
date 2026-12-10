import QtQuick
import QtQuick.Layouts
import org.kde.layershell 1.0 as LayerShell

Window {
    id: root
    // NOTE (known QML-fallback limitation): QtQuick Window exposes no `mask` property to
    // QML and LayerShellQt's QML attached type has no input-shape property, so the
    // fallback surface's input region covers the whole pill (clicks on the pill's
    // non-button areas are swallowed instead of reaching windows below). The native
    // wayland_hud.py path sets per-button wl_regions and does not have this issue;
    // the QML window is kept pill-sized to limit the affected area.
    visible: hudVisible
    color: "transparent"
    flags: Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus

    width: Math.min(960, Math.max(300, contentRow.implicitWidth + 44))
    height: Math.max(56, Math.min(220, contentRow.implicitHeight + 28))

    property string hudPosition: "top"    // "top" | "bottom"
    LayerShell.Window.layer: LayerShell.Window.LayerOverlay
    LayerShell.Window.anchors: hudPosition === "bottom"
        ? LayerShell.Window.AnchorBottom
        : LayerShell.Window.AnchorTop
    LayerShell.Window.margins.top: hudPosition === "top" ? 32 : 0
    LayerShell.Window.margins.bottom: hudPosition === "bottom" ? 56 : 0
    LayerShell.Window.keyboardInteractivity: LayerShell.Window.KeyboardInteractivityNone
    LayerShell.Window.activateOnShow: false
    LayerShell.Window.exclusionZone: -1
    LayerShell.Window.wantsToBeOnActiveScreen: true
    LayerShell.Window.scope: "deckvox-hud"

    property bool hudVisible: false
    property string hudState: "idle"      // idle | loading | listening | speaking | polishing | committed | command | error
    property string hudText: ""
    property string hudHint: ""
    property bool hudCanClear: false
    property bool hudCanRepaste: false
    property int hudRms: -1               // -1 = omitted, 0..8 = live audio RMS bucket
    property string lastRawJson: ""
    property string stateFileUrl: Qt.application.arguments.length > 1
        ? ("file://" + Qt.application.arguments[Qt.application.arguments.length - 1].split("/").map(encodeURIComponent).join("/"))
        : ""

    function accentColor() {
        if (hudState === "loading") return "#22D3EE"
        if (hudState === "speaking") return "#4ADE80"
        if (hudState === "polishing") return "#FBBF24"
        if (hudState === "committed") return "#38BDF8"
        if (hudState === "command") return "#A78BFA"
        if (hudState === "error") return "#F87171"
        return "#34D399"
    }

    function badgeLabel() {
        if (hudState === "loading") return "LOAD"
        if (hudState === "speaking") return "VOICE"
        if (hudState === "polishing") return "ASR"
        if (hudState === "committed") return "SENT"
        if (hudState === "command") return "CMD"
        if (hudState === "error") return "ERR"
        return "LIVE"
    }

    function barHeight(barIdx) {
        var weights = [0.55, 0.90, 1.0, 0.72]
        var lvl = Math.max(0, Math.min(8, root.hudRms)) / 8.0
        var scaled = Math.min(1.0, lvl * weights[barIdx] * 1.15)
        return Math.round(5 + scaled * 17)
    }

    Timer {
        interval: root.hudVisible ? 50 : 250
        running: stateFileUrl.length > 0
        repeat: true
        triggeredOnStart: true
        onTriggered: {
            var xhr = new XMLHttpRequest()
            xhr.open("GET", stateFileUrl, true)
            xhr.onreadystatechange = function() {
                if (xhr.readyState === XMLHttpRequest.DONE && (xhr.status === 200 || xhr.status === 0)) {
                    var body = xhr.responseText
                    if (!body || body.length === 0 || body === root.lastRawJson) return
                    try {
                        var data = JSON.parse(body)
                        if (!data || typeof data !== "object") return
                        root.hudVisible = !!data.visible
                        root.hudState = data.state || "idle"
                        root.hudText = data.text || ""
                        root.hudHint = data.hint || ""
                        root.hudCanClear = !!data.can_clear
                        root.hudCanRepaste = !!data.can_repaste
                        root.hudRms = (typeof data.rms === "number") ? data.rms : -1
                        if (data.position === "top" || data.position === "bottom") {
                            root.hudPosition = data.position
                        }
                        // Mark consumed only after every assignment succeeded, so a
                        // malformed/non-object body cannot poison the dedup marker.
                        root.lastRawJson = body
                    } catch (e) {
                        // Ignore transient read error
                    }
                }
            }
            xhr.send()
        }
    }

    Rectangle {
        anchors.fill: parent
        radius: 18
        color: "#EB11151E"
        border.width: 1.5
        border.color: Qt.rgba(
            Qt.color(root.accentColor()).r,
            Qt.color(root.accentColor()).g,
            Qt.color(root.accentColor()).b,
            0.72
        )

        RowLayout {
            id: contentRow
            anchors.centerIn: parent
            width: Math.min(896, implicitWidth)
            spacing: 12

            Item {
                Layout.preferredWidth: (root.hudRms >= 0 && (root.hudState === "listening" || root.hudState === "speaking")) ? 19 : 11
                Layout.preferredHeight: 22
                Layout.alignment: Qt.AlignVCenter

                Row {
                    anchors.centerIn: parent
                    spacing: 2.5
                    visible: root.hudRms >= 0 && (root.hudState === "listening" || root.hudState === "speaking")

                    Repeater {
                        model: 4
                        Rectangle {
                            width: 3
                            height: root.barHeight(index)
                            radius: 1.5
                            anchors.verticalCenter: parent.verticalCenter
                            color: root.hudRms === 0 ? "#64748B" : root.accentColor()
                            Behavior on height { NumberAnimation { duration: 65 } }
                        }
                    }
                }

                Rectangle {
                    id: dot
                    anchors.centerIn: parent
                    width: 11
                    height: 11
                    radius: 6
                    visible: !(root.hudRms >= 0 && (root.hudState === "listening" || root.hudState === "speaking"))
                    color: root.accentColor()

                    SequentialAnimation on opacity {
                        id: pulseAnim
                        running: root.hudVisible && dot.visible && (
                            root.hudState === "loading"
                            || root.hudState === "listening"
                            || root.hudState === "speaking"
                            || root.hudState === "polishing"
                        )
                        loops: Animation.Infinite
                        onRunningChanged: {
                            if (!running) dot.opacity = 1.0
                        }
                        NumberAnimation { to: 0.30; duration: root.hudState === "speaking" ? 240 : 550; easing.type: Easing.InOutSine }
                        NumberAnimation { to: 1.0; duration: root.hudState === "speaking" ? 240 : 550; easing.type: Easing.InOutSine }
                    }
                }
            }

            Rectangle {
                Layout.alignment: Qt.AlignVCenter
                radius: 6
                color: Qt.rgba(
                    Qt.color(root.accentColor()).r,
                    Qt.color(root.accentColor()).g,
                    Qt.color(root.accentColor()).b,
                    0.18
                )
                implicitWidth: badgeText.implicitWidth + 12
                implicitHeight: badgeText.implicitHeight + 6

                Text {
                    id: badgeText
                    anchors.centerIn: parent
                    text: root.badgeLabel()
                    color: root.accentColor()
                    font.pixelSize: 11
                    font.bold: true
                    font.letterSpacing: 0.8
                }
            }

            Text {
                id: mainText
                Layout.fillWidth: true
                Layout.maximumWidth: 680
                Layout.alignment: Qt.AlignVCenter
                text: root.hudText.length > 0 ? root.hudText : (root.hudHint.length > 0 ? root.hudHint : "Listening...")
                color: root.hudText.length === 0
                    ? "#94A3B8"
                    : (root.hudState === "listening" ? "#CBD5E1" : "#F8FAFC")
                font.pixelSize: 16
                font.italic: root.hudState === "listening" && root.hudText.length > 0
                font.weight: root.hudState === "committed" ? Font.DemiBold : Font.Medium
                wrapMode: Text.Wrap
                elide: Text.ElideRight
                maximumLineCount: 4
            }

            Rectangle {
                visible: root.hudCanRepaste
                Layout.alignment: Qt.AlignVCenter
                radius: height / 2
                color: repasteArea.containsMouse ? Qt.rgba(0.22, 0.74, 0.97, 0.30) : Qt.rgba(0.22, 0.74, 0.97, 0.16)
                border.width: 1
                border.color: Qt.rgba(0.22, 0.74, 0.97, 0.55)
                implicitWidth: repasteLabel.implicitWidth + 22
                implicitHeight: Math.max(38, repasteLabel.implicitHeight + 14)

                Text {
                    id: repasteLabel
                    anchors.centerIn: parent
                    text: "↻ Paste"
                    color: "#BAE6FD"
                    font.pixelSize: 12
                    font.bold: true
                }

                MouseArea {
                    id: repasteArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        console.log("DECKVOX_ACTION:paste_last")
                    }
                }
            }

            Rectangle {
                visible: root.hudCanClear
                Layout.alignment: Qt.AlignVCenter
                radius: height / 2
                color: clearArea.containsMouse ? Qt.rgba(0.97, 0.44, 0.44, 0.30) : Qt.rgba(0.97, 0.44, 0.44, 0.16)
                border.width: 1
                border.color: Qt.rgba(0.97, 0.44, 0.44, 0.55)
                implicitWidth: clearLabel.implicitWidth + 22
                implicitHeight: Math.max(38, clearLabel.implicitHeight + 14)

                Text {
                    id: clearLabel
                    anchors.centerIn: parent
                    text: "✕ Clear"
                    color: "#FECACA"
                    font.pixelSize: 12
                    font.bold: true
                }

                MouseArea {
                    id: clearArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        root.hudCanClear = false
                        console.log("DECKVOX_ACTION:clear_last")
                    }
                }
            }
        }
    }
}
