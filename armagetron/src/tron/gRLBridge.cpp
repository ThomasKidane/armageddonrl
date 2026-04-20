/*
 * gRLBridge.cpp — TCP bridge implementation for RL agent control
 *
 * Provides lockstep game control over TCP using a simple binary protocol.
 * See bridge/protocol.md for the wire format specification.
 */

#include "aa_config.h"

#ifdef RL_MODE

#include "gRLBridge.h"
#include "gGame.h"
#include "gCycle.h"
#include "gSensor.h"
#include "gAIBase.h"
#include "gArena.h"
#include "ePlayer.h"
#include "eTimer.h"
#include "eGrid.h"
#include "eGameObject.h"
#include "eTeam.h"
#include "nNetwork.h"
#include "nNetObject.h"
#include "tSysTime.h"
#include "tConfiguration.h"
#include "tSafePTR.h"
#include "gWall.h"

#include <cstring>
#include <cmath>
#include <iostream>
#include <algorithm>

// cross-platform sockets
#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
   typedef SOCKET socket_t;
#  define SOCKET_INVALID INVALID_SOCKET
#  define SHUT_RDWR SD_BOTH
   static inline int rl_close(socket_t s) { return closesocket(s); }
   static inline void rl_socket_init() {
       WSADATA wsa; WSAStartup(MAKEWORD(2,2), &wsa);
   }
   static inline void rl_socket_cleanup() { WSACleanup(); }
   // MSG_NOSIGNAL doesn't exist on Windows; send() works fine without it
#  ifndef MSG_NOSIGNAL
#    define MSG_NOSIGNAL 0
#  endif
   // Windows <windows.h> #defines SendMessage/GetMessage → ...A variants, conflicting with our method names
#  ifdef SendMessage
#    undef SendMessage
#  endif
#  ifdef GetMessage
#    undef GetMessage
#  endif
#else
#  include <sys/socket.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <unistd.h>
#  include <arpa/inet.h>
   typedef int socket_t;
#  define SOCKET_INVALID (-1)
   static inline int rl_close(socket_t s) { return close(s); }
   static inline void rl_socket_init() {}
   static inline void rl_socket_cleanup() {}
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ------------------------------------------------------------------
// singleton
// ------------------------------------------------------------------

gRLBridge& gRLBridge::Get() {
    static gRLBridge instance;
    return instance;
}

gRLBridge::~gRLBridge() {
    Shutdown();
}

// ------------------------------------------------------------------
// socket helpers
// ------------------------------------------------------------------

bool gRLBridge::SendBytes(const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < len) {
        int n = ::send(static_cast<socket_t>(client_fd_), p + sent, static_cast<int>(len - sent), MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool gRLBridge::RecvBytes(void* data, size_t len) {
    char* p = static_cast<char*>(data);
    size_t got = 0;
    while (got < len) {
        int n = ::recv(static_cast<socket_t>(client_fd_), p + got, static_cast<int>(len - got), 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

void gRLBridge::SendMessage(const std::vector<uint8_t>& payload) {
    uint32_t len = static_cast<uint32_t>(payload.size());
    SendBytes(&len, 4);
    if (len > 0)
        SendBytes(payload.data(), len);
}

std::vector<uint8_t> gRLBridge::RecvMessage() {
    uint32_t len = 0;
    if (!RecvBytes(&len, 4))
        return {};
    if (len == 0 || len > 1024 * 1024)
        return {};
    std::vector<uint8_t> buf(len);
    if (!RecvBytes(buf.data(), len))
        return {};
    return buf;
}

// ------------------------------------------------------------------
// init / shutdown
// ------------------------------------------------------------------

bool gRLBridge::Init() {
    rl_socket_init();

    listen_fd_ = static_cast<decltype(listen_fd_)>(::socket(AF_INET, SOCK_STREAM, 0));
    if (static_cast<socket_t>(listen_fd_) == SOCKET_INVALID) {
        std::cerr << "RL_BRIDGE: socket() failed\n";
        return false;
    }

    int opt = 1;
    setsockopt(static_cast<socket_t>(listen_fd_), SOL_SOCKET, SO_REUSEADDR,
               reinterpret_cast<const char*>(&opt), sizeof(opt));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0; // OS-assigned

    if (::bind(static_cast<socket_t>(listen_fd_), (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        std::cerr << "RL_BRIDGE: bind() failed\n";
        return false;
    }

    // read back the assigned port
    int addrlen = sizeof(addr);
    getsockname(static_cast<socket_t>(listen_fd_), (struct sockaddr*)&addr,
#ifdef _WIN32
                &addrlen
#else
                reinterpret_cast<socklen_t*>(&addrlen)
#endif
    );
    port_ = ntohs(addr.sin_port);

    if (::listen(static_cast<socket_t>(listen_fd_), 1) != 0) {
        std::cerr << "RL_BRIDGE: listen() failed\n";
        return false;
    }

    // print port for the Python client to read
    std::cout << "RL_PORT=" << port_ << std::endl;
    std::cout.flush();

    // wait for the first client to connect
    return AcceptClient();
}

void gRLBridge::Shutdown() {
    if (static_cast<socket_t>(client_fd_) != SOCKET_INVALID) {
        rl_close(static_cast<socket_t>(client_fd_));
#ifdef _WIN32
        client_fd_ = ~0ULL;
#else
        client_fd_ = -1;
#endif
    }
    if (static_cast<socket_t>(listen_fd_) != SOCKET_INVALID) {
        rl_close(static_cast<socket_t>(listen_fd_));
#ifdef _WIN32
        listen_fd_ = ~0ULL;
#else
        listen_fd_ = -1;
#endif
    }
    rl_socket_cleanup();
}

void gRLBridge::DisconnectClient() {
    if (static_cast<socket_t>(client_fd_) != SOCKET_INVALID) {
        rl_close(static_cast<socket_t>(client_fd_));
#ifdef _WIN32
        client_fd_ = ~0ULL;
#else
        client_fd_ = -1;
#endif
    }
}

bool gRLBridge::AcceptClient() {
    std::cerr << "RL_BRIDGE: waiting for connection on port " << port_ << "...\n";
    client_fd_ = static_cast<decltype(client_fd_)>(::accept(static_cast<socket_t>(listen_fd_), nullptr, nullptr));
    if (static_cast<socket_t>(client_fd_) == SOCKET_INVALID) {
        std::cerr << "RL_BRIDGE: accept() failed\n";
        return false;
    }
    int opt = 1;
    setsockopt(static_cast<socket_t>(client_fd_), IPPROTO_TCP, TCP_NODELAY,
               reinterpret_cast<const char*>(&opt), sizeof(opt));
    std::cerr << "RL_BRIDGE: client connected\n";
    return true;
}

// ------------------------------------------------------------------
// protocol: receive commands
// ------------------------------------------------------------------

uint8_t gRLBridge::WaitForCommand(uint32_t& seed, uint8_t& num_players,
                                   uint8_t& ai_iq,
                                   std::vector<uint8_t>& actions) {
    auto msg = RecvMessage();
    if (msg.empty()) return 0;

    uint8_t type = msg[0];
    switch (type) {
    case RL_MSG_RESET:
        if (msg.size() < 6) return 0;
        std::memcpy(&seed, &msg[1], 4);
        num_players = msg[5];
        // ai_iq is optional 7th byte (backward compat: default 100)
        ai_iq = (msg.size() >= 7) ? msg[6] : 100;
        return RL_MSG_RESET;

    case RL_MSG_STEP:
        actions.clear();
        for (size_t i = 1; i < msg.size(); i++)
            actions.push_back(msg[i]);
        return RL_MSG_STEP;

    default:
        return 0;
    }
}

// ------------------------------------------------------------------
// protocol: send state
// ------------------------------------------------------------------

static void push_float(std::vector<uint8_t>& buf, float v) {
    uint8_t bytes[4];
    std::memcpy(bytes, &v, 4);
    buf.insert(buf.end(), bytes, bytes + 4);
}

static void push_u16(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(v & 0xFF);
    buf.push_back((v >> 8) & 0xFF);
}

void gRLBridge::SendState(const RLState& state) {
    std::vector<uint8_t> buf;
    buf.reserve(512);

    buf.push_back(RL_MSG_STATE);
    buf.push_back(state.num_agents);
    push_float(buf, state.game_time);
    buf.push_back(state.done);

    for (const auto& a : state.agents) {
        push_float(buf, a.pos_x);
        push_float(buf, a.pos_y);
        push_float(buf, a.dir_x);
        push_float(buf, a.dir_y);
        push_float(buf, a.speed);
        buf.push_back(a.alive);
        push_float(buf, a.reward);

        push_u16(buf, static_cast<uint16_t>(a.rays.size()));
        for (float r : a.rays)
            push_float(buf, r);
        // ray types: 1 byte per ray (0=none, 1=rim, 2=enemy, 3=teammate, 4=self)
        for (uint8_t t : a.ray_types)
            buf.push_back(t);

        buf.push_back(static_cast<uint8_t>(a.enemies.size()));
        for (const auto& e : a.enemies) {
            push_float(buf, e.rel_x);
            push_float(buf, e.rel_y);
            push_float(buf, e.rel_dir_x);
            push_float(buf, e.rel_dir_y);
            push_float(buf, e.rel_speed);
            buf.push_back(e.alive);
        }
    }

    SendMessage(buf);
}

void gRLBridge::SendError(const std::string& msg) {
    std::vector<uint8_t> buf;
    buf.push_back(RL_MSG_ERROR);
    buf.insert(buf.end(), msg.begin(), msg.end());
    SendMessage(buf);
    Shutdown();
}

// ------------------------------------------------------------------
// state extraction
// ------------------------------------------------------------------

// helper: find all alive/recently-alive gCycle objects from player list
static std::vector<gCycle*> sg_GetCycles() {
    std::vector<gCycle*> cycles;
    for (int i = 0; i < se_PlayerNetIDs.Len(); i++) {
        ePlayerNetID* p = se_PlayerNetIDs(i);
        if (!p) continue;
        eGameObject* obj = p->Object();
        if (!obj) continue;
        gCycle* cycle = dynamic_cast<gCycle*>(obj);
        if (cycle) cycles.push_back(cycle);
    }
    return cycles;
}

RLState gRLBridge::ExtractState(float game_time, bool done) {
    RLState state;
    state.game_time = game_time;
    state.done = done ? 1 : 0;

    auto cycles = sg_GetCycles();
    state.num_agents = static_cast<uint8_t>(cycles.size());

    for (size_t idx = 0; idx < cycles.size(); idx++) {
        gCycle* cycle = cycles[idx];
        RLAgentObs obs{};

        eCoord pos = cycle->Position();
        eCoord dir = cycle->Direction();
        float speed = cycle->Speed();
        bool alive = cycle->Alive();

        obs.pos_x = pos.x;
        obs.pos_y = pos.y;
        obs.dir_x = dir.x;
        obs.dir_y = dir.y;
        obs.speed = speed;
        obs.alive = alive ? 1 : 0;
        obs.reward = 0.0f; // reward is computed by the Python side

        // cast rays in agent's local frame
        obs.rays.resize(NUM_RAYS);
        obs.ray_types.resize(NUM_RAYS);
        float max_range = 500.0f; // reasonable max sensing range
        for (int r = 0; r < NUM_RAYS; r++) {
            float angle = 2.0f * M_PI * r / NUM_RAYS;
            // rotate the agent's direction by this angle
            float cos_a = std::cos(angle);
            float sin_a = std::sin(angle);
            eCoord ray_dir(
                dir.x * cos_a - dir.y * sin_a,
                dir.x * sin_a + dir.y * cos_a
            );

            if (alive) {
                gSensor sensor(cycle, pos, ray_dir);
                sensor.detect(max_range);
                obs.rays[r] = sensor.hit;
                // encode wall type: 0=none, 1=rim, 2=enemy, 3=teammate, 4=self
                switch (sensor.type) {
                    case gSENSOR_RIM:      obs.ray_types[r] = 1; break;
                    case gSENSOR_ENEMY:    obs.ray_types[r] = 2; break;
                    case gSENSOR_TEAMMATE: obs.ray_types[r] = 3; break;
                    case gSENSOR_SELF:     obs.ray_types[r] = 4; break;
                    default:               obs.ray_types[r] = 0; break;
                }
            } else {
                obs.rays[r] = 0.0f;
                obs.ray_types[r] = 0;
            }
        }

        // enemy relative info (in this agent's frame)
        for (size_t j = 0; j < cycles.size(); j++) {
            if (j == idx) continue;
            gCycle* other = cycles[j];

            eCoord other_pos = other->Position();
            eCoord other_dir = other->Direction();

            // relative position in world frame
            eCoord rel_world = other_pos - pos;

            // rotate into agent's local frame:
            // local_x = dot(rel, dir), local_y = dot(rel, dir_perp)
            // where dir_perp = (-dir.y, dir.x)
            RLAgentObs::EnemyInfo ei;
            ei.rel_x = rel_world.x * dir.x + rel_world.y * dir.y;
            ei.rel_y = -rel_world.x * dir.y + rel_world.y * dir.x;

            // relative direction in agent's frame
            ei.rel_dir_x = other_dir.x * dir.x + other_dir.y * dir.y;
            ei.rel_dir_y = -other_dir.x * dir.y + other_dir.y * dir.x;

            ei.rel_speed = other->Speed();
            ei.alive = other->Alive() ? 1 : 0;

            obs.enemies.push_back(ei);
        }

        state.agents.push_back(obs);
    }

    return state;
}

// ------------------------------------------------------------------
// RL game loop (replaces sg_EnterGameCore for RL_MODE)
// ------------------------------------------------------------------

// game state constants (from gGame.cpp)
#define GS_CREATED              0
#define GS_TRANSFER_SETTINGS    7
#define GS_CREATE_GRID          10
#define GS_CREATE_OBJECTS       20
#define GS_TRANSFER_OBJECTS     30
#define GS_CAMERA               35
#define GS_SYNCING              40
#define GS_PLAY                 50
#define GS_DELETE_OBJECTS        60
#define GS_DELETE_GRID           70
#define GS_STATE_MAX             80

// externs from gGame.cpp (not exposed in gGame.h)
extern tCONTROLLED_PTR(gGame) sg_currentGame;
extern gGameSettings singlePlayer;
extern void sg_copySettings();

// forward decl
void sg_RLSetupGame(uint32_t seed, uint8_t num_players, uint8_t ai_iq);
void sg_RLCleanupGame();

void sg_RLGameLoop() {
    gRLBridge& bridge = gRLBridge::Get();

    if (!bridge.Init()) {
        std::cerr << "RL_BRIDGE: failed to initialize, exiting.\n";
        return;
    }

    // Outer loop: survive client disconnects and accept new connections
    bool server_alive = true;
    while (server_alive) {
        bool running = true;
        uint32_t rl_tick = 0; // our own monotonic tick counter for the episode
        while (running) {
            uint32_t seed = 0;
            uint8_t num_players = 2;
            uint8_t ai_iq = 100;
            std::vector<uint8_t> actions;

            uint8_t cmd = bridge.WaitForCommand(seed, num_players, ai_iq, actions);

            if (cmd == 0) {
                // connection closed — break inner loop to wait for new client
                std::cerr << "RL_BRIDGE: client disconnected, waiting for new connection...\n";
                running = false;
                break;
            }

            if (cmd == RL_MSG_RESET) {
                // set up a fresh game
                sg_RLSetupGame(seed, num_players, ai_iq);
                rl_tick = 0;

                // send initial state
                float gt = rl_tick * gRLBridge::TICK_DT;
                RLState state = bridge.ExtractState(gt, false);
                bridge.SendState(state);
                continue;
            }

            if (cmd == RL_MSG_STEP) {
                rl_tick++;
                float sim_time = rl_tick * gRLBridge::TICK_DT;

                // apply actions to cycles
                auto cycles = sg_GetCycles();

                for (size_t i = 0; i < actions.size() && i < cycles.size(); i++) {
                    gCycle* cycle = cycles[i];
                    if (!cycle->Alive()) continue;

                    switch (actions[i]) {
                    case RL_ACTION_TURN_LEFT:
                        if (cycle->CanMakeTurn(-1))
                            cycle->Turn(-1);
                        break;
                    case RL_ACTION_TURN_RIGHT:
                        if (cycle->CanMakeTurn(1))
                            cycle->Turn(1);
                        break;
                    default: // noop
                        break;
                    }
                }

                // step all game objects
                gNetPlayerWall::s_CopyIntoGrid();
                if (sg_currentGame && sg_currentGame->Grid()) {
                    eGameObject::s_Timestep(sg_currentGame->Grid(), sim_time, 0);
                }

                // advance the game timer to match our sim time
                if (se_mainGameTimer) {
                    se_mainGameTimer->SyncTime();
                }

                // Run AI logic — but skip any cycle that Python sent an action for.
                // If Python sent actions for ALL alive cycles (self-play mode),
                // no C++ AI runs at all.
                {
                    // Build a set of cycles that Python controls
                    std::vector<eGameObject*> python_controlled;
                    for (size_t i = 0; i < actions.size() && i < cycles.size(); i++) {
                        python_controlled.push_back(cycles[i]);
                    }
                    for (int i = se_PlayerNetIDs.Len() - 1; i >= 0; i--) {
                        gAIPlayer* ai = dynamic_cast<gAIPlayer*>(se_PlayerNetIDs(i));
                        if (!ai) continue;
                        // Check if this AI's cycle is python-controlled
                        bool skip = false;
                        for (auto* pc : python_controlled) {
                            if (ai->Object() == pc) { skip = true; break; }
                        }
                        if (!skip) ai->Timestep(sim_time);
                    }
                }

                // check for round end
                bool done = false;
                auto post_cycles = sg_GetCycles();
                int alive_count = 0;
                for (auto* c : post_cycles) {
                    if (c->Alive()) alive_count++;
                }
                // episode ends when at most 1 player is alive OR agent 0 is dead
                bool agent0_dead = (!post_cycles.empty() && !post_cycles[0]->Alive());
                if (alive_count <= 1 || post_cycles.empty() || agent0_dead) {
                    done = true;
                }

                RLState state = bridge.ExtractState(sim_time, done);

                // compute rewards: +1 win, -1 loss, +0.01 per tick alive
                for (size_t i = 0; i < state.agents.size(); i++) {
                    auto& agent = state.agents[i];
                    if (done) {
                        if (agent.alive) {
                            agent.reward = 1.0f;
                        } else {
                            agent.reward = -1.0f;
                        }
                    } else {
                        // small survival bonus
                        agent.reward = agent.alive ? 0.01f : 0.0f;
                    }
                }

                bridge.SendState(state);
                continue;
            }
        }

        // Client disconnected — clean up the game and wait for new client
        sg_RLCleanupGame();
        bridge.DisconnectClient();
        if (!bridge.AcceptClient()) {
            std::cerr << "RL_BRIDGE: failed to accept new client, exiting.\n";
            server_alive = false;
        }
    }

    bridge.Shutdown();
}

// ------------------------------------------------------------------
// game setup for RL
// ------------------------------------------------------------------

void sg_RLSetupGame(uint32_t seed, uint8_t num_players, uint8_t ai_iq) {
    // tear down any existing game
    sg_RLCleanupGame();

    // seed the RNG for spawn position variety
    std::srand(seed);

    std::cerr << "RL_BRIDGE: setting up game with " << (int)num_players
              << " players, AI_IQ=" << (int)ai_iq << ", seed=" << seed << "\n";

    sn_SetNetState(nSTANDALONE);

    // configure for local AI-only game
    sg_currentSettings = &singlePlayer;
    sg_currentSettings->numAIs = num_players;  // total cycles (learner + opponents)
    sg_currentSettings->minPlayers = 0;        // do NOT auto-fill
    sg_currentSettings->AI_IQ = static_cast<int>(ai_iq);
    sg_currentSettings->speedFactor = 0;       // normal speed (20 m/s base)
    sg_currentSettings->sizeFactor = -5;       // very small arena for faster collisions
    sg_currentSettings->autoNum = false;
    sg_currentSettings->autoIQ = false;
    sg_currentSettings->gameType = gFREESTYLE;
    sg_currentSettings->limitRounds = 100;
    sg_currentSettings->limitTime = 100000;
    sg_currentSettings->finishType = gFINISH_IMMEDIATELY;
    sg_currentSettings->minTeams = 1;
    sg_currentSettings->maxTeams = num_players + 2;
    sg_currentSettings->maxPlayersPerTeam = 1;
    sg_currentSettings->minPlayersPerTeam = 1;
    sg_currentSettings->balanceTeamsWithAIs = false;
    sg_currentSettings->maxTeamImbalance = 100;

    sg_copySettings();

    // Also force-set eTeam statics directly (config files may override our values)
    eTeam::balanceWithAIs = false;
    eTeam::minTeams = 1;
    eTeam::maxTeams = num_players + 2;
    eTeam::maxPlayers = 1;
    eTeam::minPlayers = 1;
    eTeam::maxImbalance = 100;

    // create game (sets sg_currentGame, creates grid + parser internally)
    tNEW(gGame);
    se_MakeGameTimer();

    // RE-FORCE settings BEFORE state machine runs (config files will override in StateUpdate,
    // but we need them set here AND we'll re-force again via config items)
    sg_currentSettings->numAIs = num_players;
    sg_currentSettings->minPlayers = 0;
    sg_currentSettings->AI_IQ = static_cast<int>(ai_iq);
    sg_currentSettings->balanceTeamsWithAIs = false;
    sg_currentSettings->autoNum = false;
    sg_currentSettings->autoIQ = false;
    eTeam::balanceWithAIs = false;
    eTeam::maxImbalance = 100;
    eTeam::minTeams = 1;
    eTeam::maxTeams = num_players + 2;
    sg_copySettings();

    // drive the state machine through all initialization states
    if (sg_currentGame) {
        for (int i = 0; i < 500; i++) {
            tAdvanceFrame();
            sg_currentGame->StateUpdate();
            if (sg_currentGame->GetState() >= GS_PLAY) {
                break;
            }
        }
    }

    // Post-init: if we have more cycles than requested, kill the extras
    auto cycles = sg_GetCycles();
    std::cerr << "RL_BRIDGE: spawned " << cycles.size() << " cycles"
              << ", arena size mult=" << gArena::GetSizeMultiplier()
              << ", speed mult=" << gCycle::SpeedMultiplier() << "\n";

    if ((int)cycles.size() > (int)num_players) {
        std::cerr << "RL_BRIDGE: trimming from " << cycles.size()
                  << " to " << (int)num_players << " cycles\n";
        // Kill extra cycles (keep first num_players)
        for (size_t k = num_players; k < cycles.size(); k++) {
            gCycle* extra = cycles[k];
            if (extra && extra->Alive()) {
                extra->Kill();  // instant kill
            }
        }
    }

    // reset the timer to 0 and unpause
    se_ResetGameTimer(0);
    se_PauseGameTimer(false, eTIMER_PAUSE_GAME);
}

void sg_RLCleanupGame() {
    if (sg_currentGame) {
        std::cerr << "RL_BRIDGE: cleaning up previous game\n";
        gAIPlayer::ClearAll();
        ePlayerNetID::ClearAll();
        nNetObject::ClearAllDeleted();
        sg_currentGame = NULL;
        se_KillGameTimer();
    }
}

#endif // RL_MODE

