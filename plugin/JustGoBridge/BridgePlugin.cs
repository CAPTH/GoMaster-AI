// GoMaster Bridge — BepInEx plugin for JustGo (single-player offline use).
//
// Reads the live game position from GameManager's SGF tree (private `cursor`)
// and pushes it as a UDP JSON datagram to the GoMaster assistant. This lets the
// assistant read the board from memory instead of screen recognition, with
// perfect accuracy. It is read-only: the game is never modified.
//
// Protocol: {"type":"position","size":19,"turn":"B",
//            "moves":[[x,y,c],...],"handicap":[[x,y],...]}
// Coordinates: x = column (0-based, left→right), y = row (0-based, top→bottom),
//              c: 1 = black, 2 = white (matches GoMaster's Board encoding).
using System;
using System.Collections.Generic;
using System.Net.Sockets;
using System.Text;
using BepInEx;
using BepInEx.Configuration;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;

namespace JustGoBridge
{
    [BepInPlugin("gomaster.justgo.bridge", "GoMaster Bridge", "1.0.0")]
    public class BridgePlugin : BaseUnityPlugin
    {
        private ManualLogSource _log;
        private ConfigEntry<int> _port;
        private ConfigEntry<float> _interval;

        private UdpClient _udp;
        private float _timer;
        private float _diagTimer;
        private string _lastKey = "";

        private void Awake()
        {
            _log = Logger;
            _port = Config.Bind("GoMaster", "UDPPort", 18800, "UDP port of the GoMaster assistant");
            _interval = Config.Bind("GoMaster", "PollInterval", 0.4f, "Seconds between position polls");
            _udp = new UdpClient("127.0.0.1", _port.Value);
            _log.LogInfo("GoMaster Bridge loaded (read-only, UDP " + _port.Value + ")");
        }

        private void Update()
        {
            _timer += Time.unscaledDeltaTime;
            if (_timer < _interval.Value) return;
            _timer = 0f;
            try
            {
                SendIfChanged();
            }
            catch (Exception exc)
            {
                _log.LogWarning("bridge error: " + exc.Message);
            }
        }

        private void SendIfChanged()
        {
            var gm = GameManager.m_Instance;
            _diagTimer += Time.unscaledDeltaTime;
            if (_diagTimer > 5f)
            {
                _diagTimer = 0f;
                if (gm == null)
                    _log.LogInfo("diag: GameManager.m_Instance = null");
                else
                {
                    var dtv = Traverse.Create(gm);
                    _log.LogInfo($"diag: gm ok, cursor={dtv.Field("cursor").GetValue<NodeSGF>() != null}, " +
                                 $"gameInfo={dtv.Field("gameInfo").GetValue<GameInfo>() != null}");
                }
            }
            if (gm == null) return;
            var tv = Traverse.Create(gm);
            var cursor = tv.Field("cursor").GetValue<NodeSGF>();
            var gameInfo = tv.Field("gameInfo").GetValue<GameInfo>();
            if (cursor == null || gameInfo == null || gameInfo.BoardSize <= 0) return;

            // SGF tree path from root to the cursor = the game's move history.
            var chain = new List<NodeSGF>();
            for (var n = cursor; n != null; n = n.Parent) chain.Add(n);
            chain.Reverse();

            var moves = new List<string>();
            var handicap = new List<string>();
            foreach (var node in chain)
            {
                foreach (var p in node.Placement)
                {
                    if (p.c == GoEnum.Content.Black || p.c == GoEnum.Content.White)
                        handicap.Add("[" + p.x + "," + p.y + "," + (p.c == GoEnum.Content.Black ? 1 : 2) + "]");
                }
                if (node.Move.t != NodeSGF.MoveType.None
                    && (node.Move.c == GoEnum.Content.Black || node.Move.c == GoEnum.Content.White)
                    && node.Move.x >= 0)
                    moves.Add("[" + node.Move.x + "," + node.Move.y + "," + (node.Move.c == GoEnum.Content.Black ? 1 : 2) + "]");
            }

            var turn = tv.Field("currentTurn").GetValue<GoEnum.Content>();
            var turnChar = turn == GoEnum.Content.Black ? "B" : turn == GoEnum.Content.White ? "W" : "?";

            var key = gameInfo.BoardSize + "|" + turnChar + "|" + string.Join(";", moves);
            if (key == _lastKey) return;
            _lastKey = key;

            var sb = new StringBuilder();
            sb.Append("{\"type\":\"position\",\"size\":").Append(gameInfo.BoardSize);
            sb.Append(",\"turn\":\"").Append(turnChar).Append("\"");
            sb.Append(",\"moves\":[");
            for (int i = 0; i < moves.Count; i++)
            {
                if (i > 0) sb.Append(',');
                sb.Append(moves[i]);
            }
            sb.Append("],\"handicap\":[");
            for (int i = 0; i < handicap.Count; i++)
            {
                if (i > 0) sb.Append(',');
                sb.Append(handicap[i]);
            }
            sb.Append("]}");
            var bytes = Encoding.UTF8.GetBytes(sb.ToString());
            _udp.Send(bytes, bytes.Length);
        }
    }
}
