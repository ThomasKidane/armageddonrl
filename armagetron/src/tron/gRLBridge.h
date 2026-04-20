/*
 * gRLBridge.h — TCP bridge for RL agent control of Armagetron
 *
 * When RL_MODE is defined, this module provides:
 *   - A TCP server that accepts one connection
 *   - Lockstep game control: reset / step / state emission
 *   - Egocentric observation extraction (rays, positions, etc.)
 *
 * See bridge/protocol.md for the wire format specification.
 */

#ifndef ArmageTron_RLBRIDGE_H
#define ArmageTron_RLBRIDGE_H

#include "aa_config.h"

#ifdef RL_MODE

#include <cstdint>
#include <string>
#include <vector>

// message types (keep in sync with bridge/protocol.md)
enum {
    RL_MSG_RESET = 0x01,
    RL_MSG_STEP  = 0x02,
    RL_MSG_STATE = 0x03,
    RL_MSG_ERROR = 0x04
};

// action encoding
enum {
    RL_ACTION_NOOP       = 0,
    RL_ACTION_TURN_LEFT  = 1,
    RL_ACTION_TURN_RIGHT = 2
};

// per-agent observation data
struct RLAgentObs {
    float pos_x, pos_y;
    float dir_x, dir_y;
    float speed;
    uint8_t alive;
    float reward;
    std::vector<float> rays;          // ray distances, NUM_RAYS entries
    std::vector<uint8_t> ray_types;   // what each ray hit: 0=none, 1=rim, 2=enemy, 3=teammate, 4=self
    // per-enemy relative data
    struct EnemyInfo {
        float rel_x, rel_y;
        float rel_dir_x, rel_dir_y;
        float rel_speed;
        uint8_t alive;
    };
    std::vector<EnemyInfo> enemies;
};

// full state message
struct RLState {
    uint8_t num_agents;
    float game_time;
    uint8_t done;
    std::vector<RLAgentObs> agents;
};

// bridge singleton
class gRLBridge {
public:
    // number of sensor rays per agent
    static constexpr int NUM_RAYS = 16;

    // default tick duration for lockstep simulation (seconds)
    // NOTE: 0.05s = 20 ticks/sec. Reasonable for lightcycles.
    // Faster values possible but may change game physics feel.
    static constexpr float TICK_DT = 0.05f;

    static gRLBridge& Get();

    // start TCP server, print port to stdout, wait for connection
    bool Init();

    // close sockets
    void Shutdown();

    // close only the client socket (keeps listen socket alive for reconnect)
    void DisconnectClient();

    // accept a new client on the listen socket
    bool AcceptClient();

    // block until we receive a RESET or STEP command; returns msg type
    // for RESET: fills seed, num_players, ai_iq
    // for STEP: fills actions vector
    uint8_t WaitForCommand(uint32_t& seed, uint8_t& num_players,
                           uint8_t& ai_iq,
                           std::vector<uint8_t>& actions);

    // send state message to the client
    void SendState(const RLState& state);

    // send error and close
    void SendError(const std::string& msg);

    // extract observations from the current game state for all agents
    // the caller provides the list of cycle pointers
    RLState ExtractState(float game_time, bool done);

    // port the server is listening on (valid after Init())
    int Port() const { return port_; }

private:
    gRLBridge() = default;
    ~gRLBridge();

    // raw socket helpers
    bool SendBytes(const void* data, size_t len);
    bool RecvBytes(void* data, size_t len);
    void SendMessage(const std::vector<uint8_t>& payload);
    std::vector<uint8_t> RecvMessage();

#ifdef _WIN32
    // SOCKET is unsigned __int64 on 64-bit Windows
    unsigned long long listen_fd_ = ~0ULL;
    unsigned long long client_fd_ = ~0ULL;
#else
    int listen_fd_ = -1;
    int client_fd_ = -1;
#endif
    int port_ = 0;
};

// convenience: run the RL game loop (replaces the normal sg_EnterGameCore)
void sg_RLGameLoop();

#endif // RL_MODE
#endif // ArmageTron_RLBRIDGE_H

