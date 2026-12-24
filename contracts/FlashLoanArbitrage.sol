// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title FlashLoanArbitrage
 * @notice Borrow an asset from Aave V3, swap it out and back on two V2-style
 *         routers, repay, keep the difference. Reverts unless it made a profit.
 * @dev The same code serves every chain. Deploy with the chain's Aave V3
 *      PoolAddressesProvider and the smallest profit worth the gas:
 *
 *        Ethereum  0x2f39d218133AFaB8F2B819B1066c7E434Ad94E9e  FLASH_LOAN_RECEIVER_CONTRACT
 *        Arbitrum  0xa97684ead0e402dC232d5A977953DF7ECBaB3CDb  FLASH_LOAN_RECEIVER_CONTRACT_ARB
 *        Base      0xe20fCBdBfFC4Dd138cE8b2E6FBb6CB49777ad64D  FLASH_LOAN_RECEIVER_CONTRACT_BASE
 *
 *      Contracts deployed from earlier versions cannot pay out tokens such as
 *      USDT, whose transfer() returns nothing. Redeploy before using them.
 */

interface IPoolAddressesProvider {
    function getPool() external view returns (address);
}

interface IPool {
    function flashLoanSimple(
        address receiverAddress,
        address asset,
        uint256 amount,
        bytes calldata params,
        uint16 referralCode
    ) external;

    function FLASHLOAN_PREMIUM_TOTAL() external view returns (uint128);
}

interface IUniswapV2Router {
    function swapExactTokensForTokens(
        uint256 amountIn,
        uint256 amountOutMin,
        address[] calldata path,
        address to,
        uint256 deadline
    ) external returns (uint256[] memory amounts);

    function getAmountsOut(uint256 amountIn, address[] calldata path)
        external view returns (uint256[] memory amounts);
}

interface IERC20 {
    function balanceOf(address account) external view returns (uint256);
    function transfer(address to, uint256 amount) external returns (bool);
    function approve(address spender, uint256 amount) external returns (bool);
}

contract FlashLoanArbitrage {
    IPool public immutable POOL;

    address public owner;
    address public pendingOwner;

    event ArbitrageExecuted(
        address indexed asset,
        uint256 amountBorrowed,
        uint256 profit,
        address buyDex,
        address sellDex
    );
    event OwnershipTransferStarted(address indexed from, address indexed to);
    event OwnershipTransferred(address indexed from, address indexed to);

    modifier onlyOwner() {
        require(msg.sender == owner, "Not owner");
        _;
    }

    constructor(address addressesProvider) {
        POOL = IPool(IPoolAddressesProvider(addressesProvider).getPool());
        owner = msg.sender;
    }

    /// @notice Reverts unless the trade earns more than nothing, before gas.
    function executeArbitrage(
        address asset,
        uint256 amount,
        address buyRouter,
        address sellRouter,
        address intermediateToken
    ) external onlyOwner {
        _start(asset, amount, buyRouter, sellRouter, intermediateToken, 1);
    }

    /// @notice Reverts unless the trade earns at least minProfit of `asset`.
    ///         Pass the gas cost here: a revert is cheaper than a losing fill.
    function executeArbitrageWithMinProfit(
        address asset,
        uint256 amount,
        address buyRouter,
        address sellRouter,
        address intermediateToken,
        uint256 minProfit
    ) external onlyOwner {
        _start(asset, amount, buyRouter, sellRouter, intermediateToken, minProfit);
    }

    function _start(
        address asset,
        uint256 amount,
        address buyRouter,
        address sellRouter,
        address intermediateToken,
        uint256 minProfit
    ) private {
        require(amount > 0, "Amount must be > 0");
        require(buyRouter != sellRouter, "Routers must be different");
        require(asset != intermediateToken, "Tokens must be different");

        POOL.flashLoanSimple(
            address(this),
            asset,
            amount,
            abi.encode(buyRouter, sellRouter, intermediateToken, minProfit),
            0
        );
    }

    /**
     * @notice Aave callback.
     * @dev Anyone can make the pool call this contract, but only a loan this
     *      contract asked for has it as initiator, and only the owner can ask.
     */
    function executeOperation(
        address asset,
        uint256 amount,
        uint256 premium,
        address initiator,
        bytes calldata params
    ) external returns (bool) {
        require(msg.sender == address(POOL), "Caller must be Pool");
        require(initiator == address(this), "Invalid initiator");

        (address buyRouter, address sellRouter, address intermediateToken, uint256 minProfit) =
            abi.decode(params, (address, address, address, uint256));

        uint256 bought = _swap(buyRouter, asset, intermediateToken, amount);
        uint256 returned = _swap(sellRouter, intermediateToken, asset, bought);

        // Compared with this trade's own proceeds, so that earlier profits
        // held by the contract can never pay for a losing trade.
        uint256 owed = amount + premium;
        require(returned >= owed + minProfit, "Arbitrage not profitable after fees");

        _approve(asset, address(POOL), owed);
        emit ArbitrageExecuted(asset, amount, returned - owed, buyRouter, sellRouter);
        return true;
    }

    /// @dev No per-leg minimum: executeOperation checks the final amount, and
    ///      a miss reverts everything. Output is measured, not taken from the
    ///      router, because tokens may charge a fee on transfer.
    function _swap(address router, address tokenIn, address tokenOut, uint256 amountIn)
        private
        returns (uint256)
    {
        require(amountIn > 0, "Swap amount must be > 0");
        address[] memory path = new address[](2);
        path[0] = tokenIn;
        path[1] = tokenOut;

        uint256 before = IERC20(tokenOut).balanceOf(address(this));
        _approve(tokenIn, router, amountIn);
        IUniswapV2Router(router).swapExactTokensForTokens(
            amountIn, 0, path, address(this), block.timestamp
        );
        _approve(tokenIn, router, 0);
        return IERC20(tokenOut).balanceOf(address(this)) - before;
    }

    /**
     * @notice Expected result of a trade, in asset units, before gas.
     * @return profit -1: no buy-side liquidity, -2: no sell-side liquidity
     */
    function checkArbitrage(
        address asset,
        uint256 amount,
        address buyRouter,
        address sellRouter,
        address intermediateToken
    ) external view returns (int256 profit) {
        address[] memory path = new address[](2);
        path[0] = asset;
        path[1] = intermediateToken;
        uint256 bought;
        try IUniswapV2Router(buyRouter).getAmountsOut(amount, path) returns (uint256[] memory out) {
            bought = out[1];
        } catch {
            return -1;
        }

        path[0] = intermediateToken;
        path[1] = asset;
        try IUniswapV2Router(sellRouter).getAmountsOut(bought, path) returns (uint256[] memory out) {
            uint256 premium = (amount * POOL.FLASHLOAN_PREMIUM_TOTAL() + 9999) / 10000;
            return int256(out[1]) - int256(amount + premium);
        } catch {
            return -2;
        }
    }

    // ---- owner ----------------------------------------------------------

    function withdrawToken(address token, uint256 amount) external onlyOwner {
        _call(token, abi.encodeCall(IERC20.transfer, (owner, amount)));
    }

    function withdrawAllToken(address token) external onlyOwner {
        uint256 balance = IERC20(token).balanceOf(address(this));
        require(balance > 0, "No balance");
        _call(token, abi.encodeCall(IERC20.transfer, (owner, balance)));
    }

    function withdrawETH() external onlyOwner {
        (bool ok, ) = payable(owner).call{value: address(this).balance}("");
        require(ok, "ETH transfer failed");
    }

    /// @notice Two steps, so a mistyped address cannot lock the funds.
    function transferOwnership(address newOwner) external onlyOwner {
        pendingOwner = newOwner;
        emit OwnershipTransferStarted(owner, newOwner);
    }

    function acceptOwnership() external {
        require(msg.sender == pendingOwner, "Not pending owner");
        emit OwnershipTransferred(owner, msg.sender);
        owner = msg.sender;
        pendingOwner = address(0);
    }

    // ---- ERC-20 calls that also accept tokens returning nothing ----------

    /// @dev USDT refuses to change a non-zero allowance.
    function _approve(address token, address spender, uint256 amount) private {
        (bool ok, bytes memory ret) =
            token.call(abi.encodeCall(IERC20.approve, (spender, amount)));
        if (!ok || (ret.length > 0 && !abi.decode(ret, (bool)))) {
            _call(token, abi.encodeCall(IERC20.approve, (spender, 0)));
            _call(token, abi.encodeCall(IERC20.approve, (spender, amount)));
        }
    }

    function _call(address token, bytes memory data) private {
        require(token.code.length > 0, "Not a contract");
        (bool ok, bytes memory ret) = token.call(data);
        require(ok && (ret.length == 0 || abi.decode(ret, (bool))), "Token call failed");
    }

    receive() external payable {}
}
