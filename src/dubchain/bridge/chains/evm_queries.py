"""Validated read-only EVM token calls shared by chain clients."""

from ...errors import ClientError

TOKEN_BALANCE_ABI = [
    {
        "type": "function",
        "name": "balanceOf",
        "stateMutability": "view",
        "inputs": [{"name": "owner", "type": "address"}],
        "outputs": [{"name": "balance", "type": "uint256"}],
    }
]
NFT_OWNER_ABI = [
    {
        "type": "function",
        "name": "ownerOf",
        "stateMutability": "view",
        "inputs": [{"name": "tokenId", "type": "uint256"}],
        "outputs": [{"name": "owner", "type": "address"}],
    }
]


class EVMTokenQueries:
    def _token_contract(self, address, abi):
        from web3 import Web3

        if not isinstance(address, str) or not Web3.is_address(address):
            raise ValueError("Invalid EVM contract address")
        if self.web3 is None:
            raise ClientError("EVM provider is unavailable")
        return self.web3.eth.contract(
            address=Web3.to_checksum_address(address), abi=abi
        )

    def get_token_balance(self, token_address, owner):
        from web3 import Web3

        if not isinstance(owner, str) or not Web3.is_address(owner):
            raise ValueError("Invalid EVM owner address")
        result = (
            self._token_contract(token_address, TOKEN_BALANCE_ABI)
            .functions.balanceOf(Web3.to_checksum_address(owner))
            .call()
        )
        if type(result) is not int or not 0 <= result < 2**256:
            raise ClientError("Invalid token balance returned by RPC provider")
        return result

    def get_nft_owner(self, token_address, token_id):
        from web3 import Web3

        if type(token_id) is not int or not 0 <= token_id < 2**256:
            raise ValueError("Invalid NFT token ID")
        result = (
            self._token_contract(token_address, NFT_OWNER_ABI)
            .functions.ownerOf(token_id)
            .call()
        )
        if not isinstance(result, str) or not Web3.is_address(result):
            raise ClientError("Invalid NFT owner returned by RPC provider")
        return result

    def test_connection(self):
        try:
            return bool(
                self.web3 is not None
                and self.web3.is_connected()
                and self.web3.eth.chain_id
                == (
                    self.config.testnet_chain_id
                    if getattr(self.config, "use_testnet", False)
                    else self.config.chain_id
                )
            )
        except Exception:
            return False
