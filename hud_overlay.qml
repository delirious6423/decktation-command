import QtQuick
import QtQuick.Layouts
import org.kde.layershell 1.0 as LayerShell

Window {
    id: root
    visible: hudVisible
    color: "transparent"
    flags: Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus

    width: Math.min(960, Math.max(300, contentRow.implicitWidth + 44))
    height: Math.max(54, Math.min(220, contentRow.implicitHeight + 28))

    LayerShell.Window.layer: LayerShell.Window.LayerOverlay
    LayerShell.Window.anchors: LayerShell.Window.AnchorBottom
    LayerShell.Window.margins.bottom: 34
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
    property string lastRawJson: ""
    property string stateFileUrl: Qt.application.arguments.length > 1
        ? ("file://" + Qt.application.arguments[Qt.application.arguments.length - 1])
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

    Timer {
        // Adaptive polling: responsive 50 ms when visible, power-saving 250 ms when hidden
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
                        root.lastRawJson = body
                        root.hudVisible = !!data.visible
                        root.hudState = data.state || "idle"
                        root.hudText = data.text || ""
                        root.hudHint = data.hint || ""
                        root.hudCanClear = !!data.can_clear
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
            width: Math.min(876, implicitWidth)
            spacing: 12

            Rectangle {
                id: dot
                Layout.preferredWidth: 11
                Layout.preferredHeight: 11
                Layout.alignment: Qt.AlignVCenter
                radius: 6
                color: root.accentColor()

                SequentialAnimation on opacity {
                    id: pulseAnim
                    running: root.hudVisible && (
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
                Layout.maximumWidth: 740
                Layout.alignment: Qt.AlignVCenter
                text: root.hudText.length > 0 ? root.hudText : (root.hudHint.length > 0 ? root.hudHint : "Listening...")
                color: root.hudText.length === 0
                    ? "#94A3B8"
                    : (root.hudState === "listening" ? "#CBD5E1" : "#F8FAFC")
                font.pixelSize: 16
                font.italic: root.hudState === "listening" && root.hudText.length > 0
                font.weight: root.hudState === "committed" ? Font.DemiBold : Font.Medium
                // Multi-line wrapped up to 4 lines so longer dictated segments remain readable
                wrapMode: Text.Wrap
                elide: Text.ElideRight
                maximumLineCount: 4
            }

            Rectangle {
                visible: root.hudCanClear
                Layout.alignment: Qt.AlignVCenter
                radius: height / 2
                color: clearArea.containsMouse ? Qt.rgba(0.97, 0.44, 0.44, 0.30) : Qt.rgba(0.97, 0.44, 0.44, 0.16)
                border.width: 1
                border.color: Qt.rgba(0.97, 0.44, 0.44, 0.55)
                implicitWidth: clearLabel.implicitWidth + 18
                implicitHeight: Math.max(26, clearLabel.implicitHeight + 10)

                Text {
                    id: clearLabel
                    anchors.centerIn: parent
                    text: "✕ Clear"
                    color: "#FECACA"
                    font.pixelSize: 11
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
